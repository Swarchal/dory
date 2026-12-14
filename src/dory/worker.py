"""Entry point run on the compute node: `python -m dory.worker <job_dir> <task_index>`."""

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import cloudpickle

from dory import jobfiles
from dory.errors import RemoteTaskError


def run_task(job_directory: Path, task_index: int) -> bool:
    """Run one task and write its outcome. Return True if the function succeeded."""
    try:
        with open(jobfiles.function_file(job_directory), "rb") as function_handle:
            function = cloudpickle.load(function_handle)
        with open(jobfiles.arguments_file(job_directory, task_index), "rb") as arguments_handle:
            args, kwargs = cloudpickle.load(arguments_handle)
        value = function(*args, **kwargs)
        outcome = {"succeeded": True, "value": value}
    except BaseException as error:  # noqa: BLE001 - any failure goes back to the caller
        # BaseException, so sys.exit() and friends are reported too, rather
        # than leaving no result file behind.
        if not isinstance(error, Exception):
            # Re-raising SystemExit or KeyboardInterrupt locally would stop the
            # caller's own program, so report it as an ordinary error.
            error = RemoteTaskError(f"The function raised {type(error).__name__}({error})")
        outcome = {
            "succeeded": False,
            "exception": error,
            "traceback": traceback.format_exc(),
        }

    write_outcome(jobfiles.result_file(job_directory, task_index), outcome)
    return outcome["succeeded"]


def write_outcome(path: Path, outcome: dict[str, Any]) -> None:
    try:
        data = cloudpickle.dumps(outcome)
        if not outcome["succeeded"]:
            # Some exceptions pickle but can't be rebuilt, e.g. when __init__
            # takes different arguments to those passed to super().__init__.
            cloudpickle.loads(data)
    except Exception as pickle_error:  # noqa: BLE001
        if outcome["succeeded"]:
            replacement = RemoteTaskError(f"Result could not be pickled: {pickle_error!r}")
            remote_traceback = traceback.format_exc()
        else:
            original = outcome["exception"]
            replacement = RemoteTaskError(f"{type(original).__name__}: {original}")
            remote_traceback = outcome["traceback"]
        data = cloudpickle.dumps(
            {"succeeded": False, "exception": replacement, "traceback": remote_traceback}
        )

    # Write then rename, so the local side never reads a half-written file.
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_bytes(data)
    os.replace(temporary_path, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a single dory task.")
    parser.add_argument("job_directory", type=Path)
    parser.add_argument("task_index", type=int)
    arguments = parser.parse_args(argv)

    succeeded = run_task(arguments.job_directory, arguments.task_index)
    # Exit non-zero so the task shows as FAILED in sacct; the result file still
    # carries the exception back to the local session.
    return 0 if succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
