"""`dory clean`: remove old job directories."""

import argparse
import shutil
import time
from pathlib import Path


def remove_job_directories(job_root: Path, older_than_days: float) -> int:
    """Delete job directories last modified more than `older_than_days` ago."""
    if not job_root.exists():
        return 0
    cutoff_time = time.time() - older_than_days * 24 * 60 * 60
    number_removed = 0
    for job_directory in job_root.iterdir():
        if job_directory.is_dir() and job_directory.stat().st_mtime < cutoff_time:
            shutil.rmtree(job_directory)
            number_removed += 1
    return number_removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dory")
    subcommands = parser.add_subparsers(dest="command", required=True)

    clean_parser = subcommands.add_parser("clean", help="Remove old job directories.")
    clean_parser.add_argument("--job-root", type=Path, default=Path(".dory/jobs"))
    clean_parser.add_argument("--older-than-days", type=float, default=7.0)

    arguments = parser.parse_args(argv)
    if arguments.command == "clean":
        number_removed = remove_job_directories(arguments.job_root, arguments.older_than_days)
        print(f"Removed {number_removed} job directories from {arguments.job_root}")
    return 0
