"""Analyse a (synthetic) high-content imaging screen, one task per well.

Each task segments the nuclei in its well's images and measures every cell,
returning a small per-cell table. The images themselves never leave the
shared filesystem; only their paths are sent to the cluster. The rest of the
analysis (per-well profiles, normalisation to controls, Z', hit calling) is
quick, so it runs locally on the combined results.

The example makes its own small plate of fake images:
    - 2 channels: nuclei (0) and a marker (1)
    - column 02: DMSO (negative control)
    - column 07: positive control (bright marker)
    - columns 03-06: compounds; some raise the marker, one is toxic (few cells)

Requires: `uv add numpy pandas scikit-image tifffile`.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage import draw, filters, measure, morphology, segmentation

from dory import SlurmExecutor, SlurmResources

ROWS = ["B", "C", "D"]
COLUMNS = [2, 3, 4, 5, 6, 7]
FIELDS_PER_WELL = 4
IMAGE_SIZE = 256
NEGATIVE_CONTROL_COLUMN = 2
POSITIVE_CONTROL_COLUMN = 7

# Marker brightness and cell survival for each column (1.0 = like DMSO).
MARKER_EFFECT_BY_COLUMN = {2: 1.0, 3: 1.1, 4: 2.5, 5: 1.0, 6: 1.8, 7: 4.0}
SURVIVAL_BY_COLUMN = {2: 1.0, 3: 1.0, 4: 0.9, 5: 0.3, 6: 1.0, 7: 1.0}


def analyse_well(well: str, image_paths: list[Path]) -> pd.DataFrame:
    """Segment nuclei in each field of a well and measure every cell. Runs on the cluster."""
    tables = []
    for field_number, path in enumerate(image_paths, start=1):
        image = tifffile.imread(path)  # (channel, y, x)
        nuclei_channel = filters.gaussian(image[0], sigma=1, preserve_range=True)
        nuclei_mask = nuclei_channel > filters.threshold_otsu(nuclei_channel)
        nuclei_mask = morphology.remove_small_objects(nuclei_mask, min_size=20)
        labels = measure.label(segmentation.clear_border(nuclei_mask))

        table = pd.DataFrame(
            measure.regionprops_table(
                labels,
                intensity_image=np.moveaxis(image, 0, -1),
                properties=["label", "area", "eccentricity", "intensity_mean"],
            )
        )
        table = table.rename(
            columns={
                "intensity_mean-0": "nuclei_intensity",
                "intensity_mean-1": "marker_intensity",
            }
        )
        table["field"] = field_number
        tables.append(table)

    cells = pd.concat(tables, ignore_index=True)
    cells["well"] = well
    return cells


def make_synthetic_plate(plate_directory: Path) -> dict[str, list[Path]]:
    """Write fake 2-channel TIFFs, returning {well: [image paths]}."""
    plate_directory.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(0)
    images_by_well: dict[str, list[Path]] = {}
    for row in ROWS:
        for column in COLUMNS:
            well = f"{row}{column:02d}"
            images_by_well[well] = []
            for field_number in range(1, FIELDS_PER_WELL + 1):
                number_of_cells = generator.poisson(40 * SURVIVAL_BY_COLUMN[column])
                image = np.zeros((2, IMAGE_SIZE, IMAGE_SIZE))
                for _ in range(number_of_cells):
                    centre = generator.uniform(15, IMAGE_SIZE - 15, size=2)
                    nucleus = draw.disk(
                        centre, radius=generator.uniform(5, 8), shape=image.shape[1:]
                    )
                    image[0][nucleus] = generator.normal(1000, 100)
                    marker = MARKER_EFFECT_BY_COLUMN[column] * generator.lognormal(np.log(300), 0.3)
                    image[1][nucleus] = marker
                for channel in range(2):
                    image[channel] = filters.gaussian(image[channel], sigma=1.5)
                image += generator.normal(100, 20, size=image.shape)
                image = np.clip(image, 0, 65535).astype(np.uint16)

                path = plate_directory / f"{well}_f{field_number:02d}.tif"
                tifffile.imwrite(path, image)
                images_by_well[well].append(path)
    return images_by_well


def z_prime(positive_values: pd.Series, negative_values: pd.Series) -> float:
    """Z' factor: assay quality from the control wells (> 0.5 is good)."""
    spread = 3 * (positive_values.std() + negative_values.std())
    return 1 - spread / abs(positive_values.mean() - negative_values.mean())


def summarise_plate(cells: pd.DataFrame) -> pd.DataFrame:
    """Per-well profiles, normalised to the DMSO wells on the same plate."""
    profiles = cells.groupby("well").agg(
        cell_count=("label", "size"),
        marker_intensity=("marker_intensity", "median"),
        nuclear_area=("area", "median"),
    )
    profiles["column"] = [int(well[1:]) for well in profiles.index]

    negative = profiles[profiles["column"] == NEGATIVE_CONTROL_COLUMN]
    for measurement in ["cell_count", "marker_intensity"]:
        profiles[f"{measurement}_percent_of_dmso"] = (
            100 * profiles[measurement] / negative[measurement].mean()
        )

    return profiles


def main() -> None:
    # Must be on the shared filesystem, at the same path on both sides.
    plate_directory = Path.cwd() / "example_plate"
    images_by_well = make_synthetic_plate(plate_directory)
    print(
        f"Made {sum(len(paths) for paths in images_by_well.values())} images "
        f"in {len(images_by_well)} wells"
    )

    resources = SlurmResources(
        partition="ncpu", cpus_per_task=1, memory="2G", time_limit="00:15:00"
    )
    with SlurmExecutor("nemo", resources=resources) as executor:
        cells = pd.concat(
            executor.map(analyse_well, images_by_well.keys(), images_by_well.values()),
            ignore_index=True,
        )
    print(f"Measured {len(cells)} cells")

    # Everything from here is local and quick to re-run with different choices.
    profiles = summarise_plate(cells)
    positive = profiles[profiles["column"] == POSITIVE_CONTROL_COLUMN]["marker_intensity"]
    negative = profiles[profiles["column"] == NEGATIVE_CONTROL_COLUMN]["marker_intensity"]
    print(f"Z' (marker intensity): {z_prime(positive, negative):.2f}")

    compounds = profiles[
        ~profiles["column"].isin([NEGATIVE_CONTROL_COLUMN, POSITIVE_CONTROL_COLUMN])
    ]
    # A fold-change cut-off: with only a few DMSO wells their spread is too
    # poorly estimated for z-scores to be trusted.
    is_toxic = compounds["cell_count_percent_of_dmso"] <= 50
    is_hit = (compounds["marker_intensity_percent_of_dmso"] >= 150) & ~is_toxic
    columns_to_show = ["cell_count_percent_of_dmso", "marker_intensity_percent_of_dmso"]
    print("\nHits (marker >= 150% of DMSO, cells not killed):")
    print(compounds[is_hit][columns_to_show].round(1).to_string())
    print("\nToxic wells (<= 50% of DMSO cell count):")
    print(compounds[is_toxic][columns_to_show].round(1).to_string())

    shutil.rmtree(plate_directory)


if __name__ == "__main__":
    main()
