"""Sweep a grid of parameters as a single SLURM job array.

submit_array zips its iterables like the built-in map, so build the grid with
itertools.product and split it into one list per argument.
"""

import itertools
import random

from dory import SlurmExecutor, SlurmResources


def estimate_pi(number_of_samples: int, seed: int) -> float:
    generator = random.Random(seed)
    inside = 0
    for _ in range(number_of_samples):
        x = generator.random()
        y = generator.random()
        if x * x + y * y <= 1.0:
            inside += 1
    return 4 * inside / number_of_samples


def main() -> None:
    sample_sizes = [10_000, 100_000, 1_000_000]
    seeds = [0, 1, 2, 3]
    grid = list(itertools.product(sample_sizes, seeds))
    grid_sample_sizes = [sample_size for sample_size, _ in grid]
    grid_seeds = [seed for _, seed in grid]

    resources = SlurmResources(partition="ncpu", memory="1G", time_limit="00:10:00")
    with SlurmExecutor("nemo", resources=resources) as executor:
        # One job array with 12 tasks; results come back in the same order.
        estimates = executor.map(estimate_pi, grid_sample_sizes, grid_seeds)
        for (sample_size, seed), estimate in zip(grid, estimates):
            print(f"samples={sample_size:>9,} seed={seed}  pi ~ {estimate:.5f}")


if __name__ == "__main__":
    main()
