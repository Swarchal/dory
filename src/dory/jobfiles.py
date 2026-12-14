"""Layout of a job directory on the shared filesystem.

<job_root>/<job_name>/
    job.sbatch
    function.pkl
    arguments_<task>.pkl
    result_<task>.pkl
    slurm_<task>.out
"""

import datetime
import uuid
from pathlib import Path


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
    """The --output path given to sbatch; SLURM replaces %a with the task index."""
    return job_directory / "slurm_%a.out"


def read_log_tail(path: Path, number_of_lines: int = 20) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(lines[-number_of_lines:])
