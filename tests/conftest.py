import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from dory import SlurmExecutor, slurm
from dory.errors import RemoteCommandError


class FakeSlurmRunner:
    """Pretends to be sbatch/sacct/squeue/scancel on a login node.

    With run_jobs=True, sbatch runs every array task immediately via bash, so the
    real worker code is exercised end to end, and records the outcome in sacct.
    With run_jobs=False, tasks sit in the queue (visible only to squeue).

    Mirrors Nemo: a task cancelled while pending vanishes from squeue and never
    gets a sacct record.
    """

    def __init__(self, run_jobs: bool = True) -> None:
        self.run_jobs = run_jobs
        self.commands: list[list[str]] = []
        self.task_states: dict[str, str] = {}  # what sacct reports
        self.queued_tasks: set[str] = set()  # what squeue reports (as PENDING)
        self.failures_to_simulate: dict[str, int] = {}  # program -> times to fail
        self._next_job_id = 1000

    def run(self, command: list[str], timeout_seconds: float = 120.0) -> str:
        self.commands.append(command)
        program = command[0]
        if self.failures_to_simulate.get(program, 0) > 0:
            self.failures_to_simulate[program] -= 1
            raise RemoteCommandError(command, 255, "simulated failure")
        if program == "sbatch":
            return self._sbatch(Path(command[-1]))
        if program == "sacct":
            return "".join(f"{job_id}|{state}\n" for job_id, state in self.task_states.items())
        if program == "squeue":
            return "".join(f"{job_id}|PENDING\n" for job_id in sorted(self.queued_tasks))
        if program == "scancel":
            for argument in command[1:]:
                # Expands task lists such as "123_[0-2]" into one id per task.
                self._cancel(list(slurm.parse_job_state_lines(f"{argument}|CANCELLED")))
            return ""
        if program == "sh":  # locating uv
            return "/home/user/.local/bin/uv\n"
        if program == "env":  # uv sync
            return ""
        raise AssertionError(f"Unexpected command: {command}")

    def commands_for(self, program: str) -> list[list[str]]:
        return [command for command in self.commands if command[0] == program]

    def _cancel(self, job_ids: list[str]) -> None:
        for job_id in job_ids:
            if job_id in self.queued_tasks:
                self.queued_tasks.remove(job_id)
            else:
                self.task_states[job_id] = "CANCELLED by 1234"

    def _sbatch(self, script_path: Path) -> str:
        script = script_path.read_text()
        array_match = re.search(r"--array=0-(\d+)", script)
        output_match = re.search(r'--output="([^"]+)"', script)
        assert array_match is not None and output_match is not None
        last_task_index = int(array_match.group(1))
        output_pattern = output_match.group(1)

        array_job_id = str(self._next_job_id)
        self._next_job_id += 1

        for task_index in range(last_task_index + 1):
            job_id = slurm.task_job_id(array_job_id, task_index)
            if not self.run_jobs:
                self.queued_tasks.add(job_id)
                continue
            log_path = Path(output_pattern.replace("%a", str(task_index)).replace("%%", "%"))
            with open(log_path, "w") as log_handle:
                completed = subprocess.run(
                    ["bash", str(script_path)],
                    check=False,
                    env={**os.environ, "SLURM_ARRAY_TASK_ID": str(task_index)},
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
            self.task_states[job_id] = "COMPLETED" if completed.returncode == 0 else "FAILED"
        return f"{array_job_id};fakecluster\n"


@pytest.fixture
def fake_runner() -> FakeSlurmRunner:
    return FakeSlurmRunner()


def make_executor(tmp_path: Path, runner: FakeSlurmRunner, **overrides: Any) -> SlurmExecutor:
    """A SlurmExecutor that runs the local Python and polls quickly."""
    options: dict[str, Any] = {
        "project_directory": tmp_path,
        "python_path": Path(sys.executable),
        "poll_interval_seconds": 0.01,
    }
    options.update(overrides)
    return SlurmExecutor(runner=runner, **options)


@pytest.fixture
def executor(tmp_path: Path, fake_runner: FakeSlurmRunner) -> SlurmExecutor:
    return make_executor(tmp_path, fake_runner, missing_result_grace_seconds=0.2)
