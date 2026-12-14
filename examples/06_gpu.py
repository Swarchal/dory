"""Request a GPU and check what the task can see.

Uses nvidia-smi so no GPU Python libraries are needed; in practice you would
call into e.g. PyTorch or JAX here (add them to your project with `uv add`).
"""

import os
import subprocess

from dory import SlurmExecutor, SlurmResources


def describe_gpu() -> str:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    return f"CUDA_VISIBLE_DEVICES={visible}: {query.stdout.strip()}"


def main() -> None:
    resources = SlurmResources(
        partition="ga100",
        gpus=1,
        cpus_per_task=4,
        memory="16G",
        time_limit="00:10:00",
    )
    with SlurmExecutor("nemo", resources=resources) as executor:
        print(executor.submit(describe_gpu).result())


if __name__ == "__main__":
    main()
