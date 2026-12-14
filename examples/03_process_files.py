"""Process files on the shared filesystem, one task per file.

Pass *paths* to the cluster rather than the data itself: arguments and
results are pickled through the shared filesystem, so sending a path and
returning a small summary is much cheaper than shipping large arrays.

Requires numpy in the project: `uv add numpy`.
"""

from pathlib import Path

import numpy as np

from dory import SlurmExecutor, SlurmResources


def summarise_array(path: Path) -> dict[str, float]:
    data = np.load(path)
    return {
        "mean": float(data.mean()),
        "standard_deviation": float(data.std()),
        "maximum": float(data.max()),
    }


def make_example_data(data_directory: Path, number_of_files: int) -> list[Path]:
    data_directory.mkdir(exist_ok=True)
    generator = np.random.default_rng(0)
    paths = []
    for file_index in range(number_of_files):
        path = data_directory / f"measurements_{file_index}.npy"
        np.save(path, generator.normal(loc=file_index, scale=1.0, size=1_000_000))
        paths.append(path)
    return paths


def main() -> None:
    # Must be on the shared filesystem, at the same path on both sides.
    data_directory = Path.cwd() / "example_data"
    paths = make_example_data(data_directory, number_of_files=5)

    resources = SlurmResources(partition="ncpu", memory="2G", time_limit="00:10:00")
    with SlurmExecutor("nemo", resources=resources) as executor:
        for path, summary in zip(paths, executor.map(summarise_array, paths)):
            print(f"{path.name}: {summary}")

    for path in paths:
        path.unlink()
    data_directory.rmdir()


if __name__ == "__main__":
    main()
