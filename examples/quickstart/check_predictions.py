# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check both water frames against dp test and optionally a deployed model."""

import argparse
from pathlib import (
    Path,
)

import numpy as np

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)

SYSTEM = Path("datasets/water/tiny")
DATA = SYSTEM / "set.000"
# Absolute tolerances for the single-precision Nano models on a CPU.
TOLERANCE = {"energy": 1e-4, "force": 1e-5, "virial": 1e-4}
UNITS = {"energy": "eV", "force": "eV/Å", "virial": "eV"}


def read_frame(frame_index: int) -> AtomicFrames:
    """Read one periodic configuration in Å with the original atom order."""
    return AtomicFrames(
        positions=np.load(DATA / "coord.npy")[frame_index].reshape(1, 192, 3),
        atom_types=np.loadtxt(SYSTEM / "type.raw", dtype=int),
        type_map=tuple((SYSTEM / "type_map.raw").read_text(encoding="utf-8").split()),
        pbc=True,
        cell=np.load(DATA / "box.npy")[frame_index].reshape(1, 3, 3),
    )


def predict(
    session: infer.Session, frames: AtomicFrames, *, virial: bool = False
) -> dict[str, np.ndarray]:
    """Evaluate one water frame and check the validity of every returned row."""
    np.testing.assert_equal(tuple(session.type_map), ("O", "H"))
    shapes = {"energy": (1,), "force": (1, 192, 3)}
    if virial:
        shapes["virial"] = (1, 3, 3)
    result = session.predict(frames, outputs=tuple(shapes))
    values = {}
    for name, shape in shapes.items():
        valid_shape = (1, 192) if name == "force" else (1,)
        np.testing.assert_array_equal(
            result.valid(name), np.ones(valid_shape, dtype=bool), strict=True
        )
        values[name] = np.asarray(result[name])
        np.testing.assert_equal(values[name].shape, shape)
        if not np.isfinite(values[name]).all():
            raise ValueError(f"Nonfinite {name} in the Python prediction.")
    return values


def _details(suffix: str) -> dict[str, np.ndarray]:
    """Check source and row identities before extracting the named columns."""
    path = Path(f"details.{suffix}.out")
    with path.open(encoding="utf-8") as stream:
        source = stream.readline().strip().split(maxsplit=3)
        np.testing.assert_equal(source[:3], ["#", "source", "0"])
        np.testing.assert_equal(Path(source[3]).resolve(), SYSTEM.resolve())
        quantity = "energy" if suffix == "e" else "force"
        np.testing.assert_equal(
            stream.readline().strip(), f"# quantity {quantity} [{UNITS[quantity]}]"
        )
        columns = stream.readline().removeprefix("#").split()
        rows = dict(zip(columns, np.loadtxt(stream, ndmin=2).T, strict=True))
    width = 1 if suffix == "e" else 192
    np.testing.assert_array_equal(rows["frame"], np.repeat([0, 1], width))
    np.testing.assert_array_equal(rows["source"], 0)
    for flag in ("observed", "valid", "compared"):
        np.testing.assert_array_equal(rows[flag], 1)
    if suffix == "e":
        np.testing.assert_array_equal(rows["natoms"], 192)
    else:
        np.testing.assert_array_equal(rows["slot"], np.tile(np.arange(192), 2))
    return rows


def _compare(name: str, actual: np.ndarray, expected: np.ndarray, source: str) -> None:
    difference = np.abs(actual - expected)
    index = tuple(
        int(i) for i in np.unravel_index(difference.argmax(), difference.shape)
    )
    print(
        f"{source} vs Python, {name}: maximum absolute difference "
        f"{difference[index]:.6g} {UNITS[name]} at {index} "
        f"(tolerance {TOLERANCE[name]:g} {UNITS[name]})"
    )
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=TOLERANCE[name], equal_nan=False
    )


def check_details(prediction: dict[str, np.ndarray]) -> None:
    """Recompute energy per atom and force component RMSE from the detail files."""
    energy = _details("e")
    force = _details("f")
    reference = np.column_stack([force[f"data_f{axis}"] for axis in "xyz"])
    predicted = np.column_stack([force[f"pred_f{axis}"] for axis in "xyz"])
    np.testing.assert_array_equal(energy["data_e"], np.load(DATA / "energy.npy"))
    np.testing.assert_array_equal(
        reference, np.load(DATA / "force.npy").reshape(384, 3)
    )
    _compare("energy", energy["pred_e"], prediction["energy"], "dp test")
    _compare("force", predicted.reshape(2, 192, 3), prediction["force"], "dp test")
    residual = (energy["pred_e"] - energy["data_e"]) / 192
    energy_rmse = np.sqrt(np.mean(residual**2))
    force_rmse = np.sqrt(np.mean((predicted - reference) ** 2))
    if not np.isfinite([energy_rmse, force_rmse]).all():
        raise ValueError(
            "Expected finite energy and force errors on both water frames."
        )
    print(f"Energy RMSE over {residual.size} frames: {energy_rmse:.6e} eV/atom")
    print(f"Force RMSE over {predicted.size} components: {force_rmse:.6e} eV/Å")


def _evaluate(path: Path, *, virial: bool) -> dict[str, np.ndarray]:
    with infer.open_session(path, device="cpu") as session:
        frames = [predict(session, read_frame(i), virial=virial) for i in range(2)]
    return {
        name: np.concatenate([frame[name] for frame in frames]) for name in frames[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployed", type=Path, help="CPU .pt2 program to compare.")
    args = parser.parse_args()
    if args.deployed is not None and args.deployed.suffix != ".pt2":
        parser.error("--deployed requires a frozen .pt2 program.")
    source = _evaluate(Path("model.ckpt-2.pt"), virial=args.deployed is not None)
    check_details(source)
    if args.deployed is not None:
        deployed = _evaluate(args.deployed, virial=True)
        for name, values in source.items():
            _compare(name, deployed[name], values, "deployment")


if __name__ == "__main__":
    main()
