"""Layout of a job directory on the shared filesystem.

<job_root>/<job_name>/
    job.sbatch
    function.pkl
    arguments_<task>.pkl
    result_<task>.pkl
    slurm_<task>.out
"""

import datetime
import re
import shutil
import uuid
from pathlib import Path

JOB_DIRECTORY_NAME_PATTERN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{8}")


def create_job_directory(job_root: Path) -> Path:
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    job_directory = job_root / f"{timestamp}-{uuid.uuid4().hex[:8]}"
    job_directory.mkdir(parents=True)
    return job_directory


def script_file(job_directory: Path) -> Path:
    return job_directory / "job.sbatch"


def function_file(job_directory: Path) -> Path:
    return job_directory / "function.pkl"


def arguments_file(job_directory: Path, task_index: int) -> Path:
    return job_directory / f"arguments_{task_index}.pkl"


def result_file(job_directory: Path, task_index: int) -> Path:
    return job_directory / f"result_{task_index}.pkl"


def log_file(job_directory: Path, task_index: int) -> Path:
    return job_directory / f"slurm_{task_index}.out"


def log_file_pattern(job_directory: Path) -> Path:
    """The --output path given to sbatch; SLURM replaces %a with the task index.

    Any "%" already in the directory is doubled so SLURM leaves it alone.
    """
    return Path(str(job_directory).replace("%", "%%")) / "slurm_%a.out"


def is_job_directory(path: Path) -> bool:
    """True if `path` looks like a directory made by create_job_directory."""
    return (
        path.is_dir()
        and JOB_DIRECTORY_NAME_PATTERN.fullmatch(path.name) is not None
        and script_file(path).exists()
    )


def last_modified_time(job_directory: Path) -> float:
    """The newest modification time of the directory or any file in it."""
    modified_times = [job_directory.stat().st_mtime]
    for path in job_directory.iterdir():
        modified_times.append(path.stat().st_mtime)
    return max(modified_times)


# Enough for the last lines of a log, without reading a huge log in full.
LOG_TAIL_BYTES = 64 * 1024


def read_log_tail(path: Path, number_of_lines: int = 20) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as log_handle:
        log_handle.seek(max(0, path.stat().st_size - LOG_TAIL_BYTES))
        lines = log_handle.read().decode(errors="replace").splitlines()
    return "\n".join(lines[-number_of_lines:])


class JobDirectoryCleaner:
    """Deletes a submission's files as its tasks finish.

    Each task's arguments, result and log are removed as soon as that task's
    outcome has been read, so large data doesn't linger on disk. The whole job
    directory (and job_root, if it is then empty) goes once every task is done.
    """

    def __init__(self, job_directory: Path, number_of_tasks: int, keep_files: bool) -> None:
        self.job_directory = job_directory
        self.keep_files = keep_files
        self._unfinished_tasks = set(range(number_of_tasks))

    def task_finished(self, task_index: int) -> None:
        self._unfinished_tasks.discard(task_index)
        if self.keep_files:
            return
        arguments_file(self.job_directory, task_index).unlink(missing_ok=True)
        result_file(self.job_directory, task_index).unlink(missing_ok=True)
        log_file(self.job_directory, task_index).unlink(missing_ok=True)
        if not self._unfinished_tasks:
            remove_job_directory(self.job_directory)


def remove_job_directory(job_directory: Path) -> None:
    """Delete a job directory, and job_root too if nothing else is left in it."""
    shutil.rmtree(job_directory, ignore_errors=True)
    remove_if_empty(job_directory.parent)


def remove_if_empty(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass  # not empty, or already gone
