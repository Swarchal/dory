"""Less common options, in one place.

- extra_options passes any other sbatch flag through (`--name=value`, or
  just `--name` when the value is "").
- One executor can be reused for several submissions, and different
  executors can use different resources.
- keep_job_files keeps pickles and SLURM logs for debugging.
- timeout / cancel stop waiting on, or kill, a task.
- ssh_host=None runs sbatch directly, for scripts run on the login node.
"""

from concurrent.futures import CancelledError
from pathlib import Path

from dory import SlurmExecutor, SlurmResources


def add(x: int, y: int) -> int:
    return x + y


def main() -> None:
    small = SlurmResources(
        partition="ncpu",
        memory="1G",
        time_limit="00:05:00",
        job_name="dory-example",
        extra_options={"mail-type": "NONE", "requeue": ""},
    )
    with SlurmExecutor("nemo", resources=small, keep_job_files=True) as executor:
        future = executor.submit(add, 1, 2)
        print(f"{future.result()} (job files kept in {future.job_directory})")

    # Give up waiting after 10 seconds, then cancel the task.
    with SlurmExecutor("nemo", resources=small) as executor:
        future = executor.submit(add, 3, 4)
        try:
            print(future.result(timeout=10))
        except TimeoutError:
            print(f"Not finished after 10s, cancelling {future.job_id}")
            if future.cancel():
                try:
                    future.result()
                except CancelledError:
                    print("Cancelled")
            else:
                print(f"Finished just in time: {future.result()}")

    # Explicit paths; useful when the script isn't run from the project root.
    project_directory = Path.cwd()
    executor = SlurmExecutor(
        "nemo",
        resources=small,
        project_directory=project_directory,
        job_root=project_directory / ".dory",
        poll_interval_seconds=2,
    )
    print(executor.submit(add, 5, 6).result())
    executor.shutdown()


if __name__ == "__main__":
    main()
