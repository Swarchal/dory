"""What happens when tasks go wrong.

- An exception raised by your function is re-raised locally, with the
  remote traceback attached as a note.
- A task killed by SLURM (out of memory, time limit, cancelled) raises
  JobFailedError, which carries the SLURM state and the end of the job log.
- future.exception() returns the error instead of raising it, which is handy
  for collecting failures from a large array without stopping at the first.
"""

from dory import JobFailedError, SlurmExecutor, SlurmResources


def parse_number(text: str) -> float:
    return float(text)


def use_too_much_memory() -> int:
    print("allocating 2 GB in a 200 MB job...", flush=True)
    data = b"x" * (2 * 1024**3)  # written, so it really counts against the limit
    return len(data)


def main() -> None:
    resources = SlurmResources(partition="ncpu", memory="200M", time_limit="00:05:00")
    with SlurmExecutor("nemo", resources=resources) as executor:
        # 1. A Python exception inside the function.
        future = executor.submit(parse_number, "not a number")
        try:
            future.result()
        except ValueError as error:
            print(f"Caught {error!r}")
            print(error.__notes__[0])

        # 2. Collect successes and failures from an array without raising.
        texts = ["1.5", "two", "3", "4.0.0"]
        futures = executor.submit_array(parse_number, texts)
        for text, future in zip(texts, futures):
            error = future.exception()
            if error is None:
                print(f"{text!r} -> {future.result()}")
            else:
                print(f"{text!r} failed: {error!r}")

        # 3. The task is killed by SLURM, so no Python exception comes back.
        future = executor.submit(use_too_much_memory)
        try:
            future.result()
        except JobFailedError as error:
            print(f"Job {error.job_id} ended in state {error.state}")
            print(f"Last lines of its log:\n{error.log_tail}")


if __name__ == "__main__":
    main()
