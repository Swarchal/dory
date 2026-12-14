from pathlib import Path

from dory import slurm
from dory.slurm import SlurmResources
from dory.ssh import SSHRunner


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
    assert "#SBATCH --output=/nemo/jobs/abc/slurm_%a.out" in script
    assert "#SBATCH --chdir=/nemo/project" in script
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

    def run(self, command: list[str]) -> str:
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
