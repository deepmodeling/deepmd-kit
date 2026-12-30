# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare nonperiodic QM9 molecules for Uni-Mol masking."""

from pathlib import (
    Path,
)

import dpdata


def main() -> None:
    source = Path(__file__).resolve().parents[2] / "datasets" / "qm9" / "bands"
    destination = Path("datasets/qm9/unimol")
    datasets = {}
    for split, system in (("train", "train/0"), ("validation", "validation")):
        path = source / system
        molecules = dpdata.MultiSystems.from_file(
            str(path), fmt="deepmd/npy/mixed", labeled=False
        )
        if not molecules.get_nframes():
            raise ValueError(f"No QM9 frames found in {path}. Keep {source} in place.")
        datasets[split] = molecules

    destination.mkdir(parents=True)
    for split, molecules in datasets.items():
        molecules.to("lmdb", str(destination / f"{split}.lmdb"))


if __name__ == "__main__":
    main()
