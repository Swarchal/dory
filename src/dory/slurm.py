"""Thin wrappers around sbatch, sacct and scancel."""

import shlex
from dataclasses import dataclass, field
from pathlib import Path

from dory import jobfiles
from dory.errors import DoryError, RemoteCommandError
from dory.ssh import CommandRunner, last_output_line

COMPLETED_STATE = "COMPLETED"
# Not known to sacct or squeue: either just submitted, or cancelled while pending.
MISSING_STATE = "MISSING"
FAILURE_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "OUT_OF_MEMORY",
    "TIMEOUT",
}
# Slurm may requeue a task after these (JobRequeue=1 on Nemo, or --requeue),
# in which case sacct later shows it as PENDING/RUNNING again.
REQUEUEABLE_STATES = {"NODE_FAIL", "PREEMPTED"}


@dataclass
class SlurmResources:
    """Resources requested for every task in a submission.

    `extra_options` is passed through as `--name=value`; use an empty string
    for flags without a value, e.g. {"exclusive": ""}.
    """

    partition: str | None = None
    cpus_per_task: int = 1
    memory: str | None = None
    time_limit: str | None = None
    gpus: int | None = None
    job_name: str = "dory"
    extra_options: dict[str, str] = field(default_factory=dict)

    def to_sbatch_options(self) -> dict[str, str]:
        options = {
            "job-name": self.job_name,
            "cpus-per-task": str(self.cpus_per_task),
        }
        if self.partition is not None:
            options["partition"] = self.partition
        if self.memory is not None:
            options["mem"] = self.memory
        if self.time_limit is not None:
            options["time"] = self.time_limit
        if self.gpus is not None:
            options["gpus"] = str(self.gpus)
        options.update(self.extra_options)
        return options


def build_sbatch_script(
    job_directory: Path,
    project_directory: Path,
    python_path: Path,
    resources: SlurmResources,
    number_of_tasks: int,
) -> str:
    options = resources.to_sbatch_options()
    options["array"] = f"0-{number_of_tasks - 1}"
    options["output"] = quote_sbatch_path(jobfiles.log_file_pattern(job_directory))
    options["chdir"] = quote_sbatch_path(project_directory)

    lines = ["#!/bin/bash"]
    for name, value in options.items():
        if value == "":
            lines.append(f"#SBATCH --{name}")
        else:
            lines.append(f"#SBATCH --{name}={value}")
    lines.append("")
    lines.append("set -euo pipefail")
    worker_command = [str(python_path), "-m", "dory.worker", str(job_directory)]
    lines.append(f'exec {shlex.join(worker_command)} "$SLURM_ARRAY_TASK_ID"')
    return "\n".join(lines) + "\n"


def quote_sbatch_path(path: Path) -> str:
    """Double-quote a path for an #SBATCH line, so spaces don't split it."""
    if '"' in str(path):
        raise DoryError(f"Paths containing double quotes are not supported: {path}")
    return f'"{path}"'


def submit_array_job(runner: CommandRunner, script_path: Path) -> str:
    """Submit a job script and return the array job id."""
    output = runner.run(["sbatch", "--parsable", str(script_path)])
    # --parsable prints "jobid" or "jobid;cluster".
    array_job_id = last_output_line(output).split(";")[0]
    if not array_job_id.isdigit():
        raise DoryError(f"Could not read a job id from the sbatch output: {output!r}")
    return array_job_id


def expand_task_indices(index_text: str) -> list[int]:
    """Expand a SLURM array index list such as "0,2-5%2" into [0, 2, 3, 4, 5].

    The optional "%N" suffix is the concurrency limit and is ignored.
    """
    index_text = index_text.split("%")[0]
    indices = []
    for part in index_text.split(","):
        if "-" in part:
            first, last = part.split("-")
            indices.extend(range(int(first), int(last) + 1))
        else:
            indices.append(int(part))
    return indices


def parse_job_state_lines(output: str) -> dict[str, str]:
    """Parse "JobID|State" lines from sacct or squeue into {"<array_id>_<task>": state}.

    Pending (or cancelled-while-pending) array tasks are reported together as
    one line, e.g. "123_[0-9]|PENDING"; these are expanded to one entry per task.
    """
    states = {}
    for line in output.splitlines():
        line = line.strip()
        if "|" not in line:
            continue  # blank, or noise from the remote login shell
        job_id, state = line.split("|")[:2]
        # e.g. "CANCELLED by 12345" -> "CANCELLED"
        state = state.split()[0] if state else "UNKNOWN"
        if job_id.endswith("]") and "_[" in job_id:
            array_job_id, index_text = job_id[:-1].split("_[")
            for task_index in expand_task_indices(index_text):
                states[task_job_id(array_job_id, task_index)] = state
        else:
            states[job_id] = state
    return states


def query_job_states(runner: CommandRunner, array_job_ids: list[str]) -> dict[str, str]:
    """Return {"<array_id>_<task>": state} from the accounting database (sacct).

    Note: a task cancelled while still pending gets no accounting record, and
    newly submitted jobs may not appear yet; see query_queue_states.
    """
    if not array_job_ids:
        return {}
    output = runner.run(
        [
            "sacct",
            "--jobs",
            ",".join(array_job_ids),
            "--format=JobID,State",
            "--parsable2",
            "--noheader",
            "--allocations",
        ]
    )
    return parse_job_state_lines(output)


def query_queue_states(runner: CommandRunner, array_job_ids: list[str]) -> dict[str, str]:
    """Return {"<array_id>_<task>": state} for tasks still in the queue (squeue)."""
    if not array_job_ids:
        return {}
    try:
        output = runner.run(
            [
                "squeue",
                "--jobs",
                ",".join(array_job_ids),
                "--array",
                "--noheader",
                "--format=%i|%T",
            ]
        )
    except RemoteCommandError as error:
        # Asking about a single job that has left Slurm's memory is an error
        # (several ids, some unknown, is not), but it just means "not queued".
        if "Invalid job id" in error.stderr:
            return {}
        raise
    return parse_job_state_lines(output)


def task_job_id(array_job_id: str, task_index: int) -> str:
    """The SLURM id of one array task, e.g. "123_4"."""
    return f"{array_job_id}_{task_index}"


def format_task_ids(array_job_id: str, task_indices: list[int]) -> str:
    """Format tasks of one array compactly for scancel, e.g. "123_[0-2,5]"."""
    # Group consecutive indices into [first, last] ranges.
    ranges: list[list[int]] = []
    for task_index in sorted(task_indices):
        if ranges and task_index == ranges[-1][1] + 1:
            ranges[-1][1] = task_index
        else:
            ranges.append([task_index, task_index])
    parts = [str(first) if first == last else f"{first}-{last}" for first, last in ranges]
    return f"{array_job_id}_[{','.join(parts)}]"


def cancel_jobs(runner: CommandRunner, job_ids: list[str]) -> None:
    """Run scancel. Job ids may be single tasks ("123_4") or task lists ("123_[0-9]")."""
    if job_ids:
        runner.run(["scancel", *job_ids])
