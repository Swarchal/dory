"""`dory clean`: remove old job directories."""

import argparse
import shutil
import time
from pathlib import Path

from dory import jobfiles


def remove_job_directories(job_root: Path, older_than_days: float) -> int:
    """Delete job directories in which nothing has changed for `older_than_days`.

    Only directories that dory created are touched (named like
    20250101-120000-0123abcd and containing job.sbatch), so a mistaken
    --job-root can't delete anything else.
    """
    if not job_root.exists():
        return 0
    cutoff_time = time.time() - older_than_days * 24 * 60 * 60
    number_removed = 0
    for path in job_root.iterdir():
        if not jobfiles.is_job_directory(path):
            continue
        if jobfiles.last_modified_time(path) < cutoff_time:
            shutil.rmtree(path)
            number_removed += 1
    return number_removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dory")
    subcommands = parser.add_subparsers(dest="command", required=True)

    clean_parser = subcommands.add_parser("clean", help="Remove old job directories.")
    clean_parser.add_argument("--job-root", type=Path, default=Path(".dory"))
    clean_parser.add_argument("--older-than-days", type=float, default=7.0)

    arguments = parser.parse_args(argv)
    if arguments.command == "clean":
        number_removed = remove_job_directories(arguments.job_root, arguments.older_than_days)
        print(f"Removed {number_removed} job directories from {arguments.job_root}")
    return 0
