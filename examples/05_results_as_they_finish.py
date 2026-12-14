"""Handle results in the order tasks finish, rather than the order submitted.

future.done() checks without blocking, so a simple polling loop is enough.
"""

import random
import time

from dory import SlurmExecutor, SlurmResources


def slow_square(x: int) -> int:
    time.sleep(random.uniform(5, 60))
    return x * x


def main() -> None:
    resources = SlurmResources(partition="ncpu", memory="1G", time_limit="00:05:00")
    with SlurmExecutor("nemo", resources=resources, poll_interval_seconds=5) as executor:
        futures = executor.submit_array(slow_square, range(8))
        unfinished = list(futures)
        while unfinished:
            still_running = []
            for future in unfinished:
                if future.done():
                    print(f"task {future.task_index} finished: {future.result()}")
                else:
                    still_running.append(future)
            unfinished = still_running
            time.sleep(5)


if __name__ == "__main__":
    main()
