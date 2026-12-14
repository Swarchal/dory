"""Run a single function on the cluster and get its result back."""

import socket

from dory import SlurmExecutor, SlurmResources


def greet(name: str, excited: bool = False) -> str:
    punctuation = "!" if excited else "."
    return f"Hello {name}, from {socket.gethostname()}{punctuation}"


def main() -> None:
    resources = SlurmResources(partition="ncpu", memory="1G", time_limit="00:05:00")
    with SlurmExecutor("nemo", resources=resources) as executor:
        future = executor.submit(greet, "world", excited=True)
        print(f"Submitted SLURM job {future.job_id}, waiting...")
        print(future.result())


if __name__ == "__main__":
    main()
