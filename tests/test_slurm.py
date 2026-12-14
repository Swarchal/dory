from pathlib import Path

import pytest

from dory import slurm
from dory.errors import DoryError, RemoteCommandError
from dory.slurm import SlurmResources
from dory.ssh import LocalRunner, SSHRunner


def test_build_sbatch_script_includes_resources_and_array() -> None:
    resources = SlurmResources(
        partition="ncpu",
        cpus_per_task=4,
        memory="16G",
        time_limit="01:00:00",
        extra_options={"exclusive": "", "qos": "short"},
    )
    script = slurm.build_sbatch_script(
        job_directory=Path("/nemo/jobs/abc"),
        project_directory=Path("/nemo/project"),
        python_path=Path("/nemo/project/.venv-nemo/bin/python"),
        resources=resources,
        number_of_tasks=5,
    )
    assert script.startswith("#!/bin/bash\n")
    assert "#SBATCH --partition=ncpu" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --mem=16G" in script
    assert "#SBATCH --time=01:00:00" in script
    assert "#SBATCH --exclusive\n" in script
    assert "#SBATCH --qos=short" in script
    assert "#SBATCH --array=0-4" in script
    assert '#SBATCH --output="/nemo/jobs/abc/slurm_%a.out"' in script
    assert '#SBATCH --chdir="/nemo/project"' in script
    assert (
        'exec /nemo/project/.venv-nemo/bin/python -m dory.worker /nemo/jobs/abc "$SLURM_ARRAY_TASK_ID"'
        in script
    )


def test_expand_task_indices() -> None:
    assert slurm.expand_task_indices("0-2") == [0, 1, 2]
    assert slurm.expand_task_indices("0,2") == [0, 2]
    assert slurm.expand_task_indices("0,3-5%2") == [0, 3, 4, 5]


def test_parse_job_state_lines_expands_array_ranges() -> None:
    # Formats observed on Nemo (Slurm 25.11).
    output = (
        "123_0|COMPLETED\n"
        "123_1|CANCELLED by 30030974\n"
        "123_[2-3%2]|PENDING\n"
        "456_[0,2]|CANCELLED by 30030974\n"
        "\n"
    )
    assert slurm.parse_job_state_lines(output) == {
        "123_0": "COMPLETED",
        "123_1": "CANCELLED",
        "123_2": "PENDING",
        "123_3": "PENDING",
        "456_0": "CANCELLED",
        "456_2": "CANCELLED",
    }


class RecordingRunner:
    def __init__(self, output: str) -> None:
        self.output = output
        self.commands: list[list[str]] = []

    def run(self, command: list[str], timeout_seconds: float = 120.0) -> str:
        self.commands.append(command)
        return self.output


def test_submit_array_job_parses_job_id_with_cluster() -> None:
    runner = RecordingRunner("4567;nemo\n")
    assert slurm.submit_array_job(runner, Path("/x/job.sbatch")) == "4567"
    assert runner.commands == [["sbatch", "--parsable", "/x/job.sbatch"]]


def test_query_job_states_skips_sacct_when_nothing_watched() -> None:
    runner = RecordingRunner("")
    assert slurm.query_job_states(runner, []) == {}
    assert runner.commands == []


def test_ssh_command_quotes_remote_arguments() -> None:
    command = SSHRunner("nemo").build_ssh_command(["sbatch", "/path with space/job.sbatch"])
    assert command[0] == "ssh"
    assert "BatchMode=yes" in command
    assert command[-2] == "nemo"
    assert command[-1] == "sbatch '/path with space/job.sbatch'"


def test_sbatch_script_quotes_paths_with_spaces_and_percent_signs() -> None:
    script = slurm.build_sbatch_script(
        job_directory=Path("/nemo/my jobs/50%/abc"),
        project_directory=Path("/nemo/my project"),
        python_path=Path("/nemo/my project/.venv-nemo/bin/python"),
        resources=SlurmResources(),
        number_of_tasks=1,
    )
    assert '#SBATCH --output="/nemo/my jobs/50%%/abc/slurm_%a.out"' in script
    assert '#SBATCH --chdir="/nemo/my project"' in script


def test_submit_array_job_ignores_login_shell_noise() -> None:
    runner = RecordingRunner("Loading module foo\n4567\n")
    assert slurm.submit_array_job(runner, Path("/x/job.sbatch")) == "4567"


def test_submit_array_job_rejects_output_without_job_id() -> None:
    with pytest.raises(DoryError):
        slurm.submit_array_job(RecordingRunner("Submitted nothing\n"), Path("/x/job.sbatch"))


def test_parse_job_state_lines_skips_noise() -> None:
    assert slurm.parse_job_state_lines("Welcome to Nemo\n123_0|RUNNING\n") == {"123_0": "RUNNING"}


class FailingRunner:
    def __init__(self, stderr: str) -> None:
        self.stderr = stderr

    def run(self, command: list[str], timeout_seconds: float = 120.0) -> str:
        raise RemoteCommandError(command, 1, self.stderr)


def test_query_queue_states_treats_purged_job_as_not_queued() -> None:
    runner = FailingRunner("slurm_load_jobs error: Invalid job id specified")
    assert slurm.query_queue_states(runner, ["123"]) == {}


def test_query_queue_states_raises_other_errors() -> None:
    with pytest.raises(RemoteCommandError):
        slurm.query_queue_states(FailingRunner("Connection refused"), ["123"])


def test_format_task_ids_groups_consecutive_tasks() -> None:
    assert slurm.format_task_ids("123", [5, 0, 1, 2, 7, 8]) == "123_[0-2,5,7-8]"
    assert slurm.format_task_ids("123", [4]) == "123_[4]"


def test_ssh_command_does_not_read_stdin() -> None:
    assert "-n" in SSHRunner("nemo").build_ssh_command(["true"])


def test_runner_does_not_pass_on_stdin() -> None:
    # Would block (or swallow the caller's input) if stdin were inherited.
    assert LocalRunner().run(["cat"]) == ""


def test_runner_times_out() -> None:
    with pytest.raises(RemoteCommandError, match="timed out"):
        LocalRunner().run(["sleep", "5"], timeout_seconds=0.1)
