# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate deployment declarations and pin delayed reads to one file."""

import json
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)
from zipfile import (
    ZipFile,
)

import pytest

from deepmd.deploy import (
    package,
)

pytestmark = pytest.mark.cpu_ci


def _manifest(identity: str) -> package.Manifest:
    """Two members with distinct bytes expose reads from a replacement file."""
    inputs = package.frame_inputs("float64", periodic=False)
    outputs = (package.TensorSpec("energy", "float64", (), "eV"),)
    entries = tuple(
        package.Entry(
            entry_id=name,
            device="cpu",
            boundary="open",
            layout="padded",
            frame_count=0,
            atom_count=0,
            inputs=inputs,
            outputs=outputs,
            program=f"data/deepmd/programs/{name}.pt2",
            size=1,
            torch_version="2.13.0",
        )
        for name in ("first", "second")
    )
    return package.Manifest(identity, "water", ("O", "H"), 4.0, entries)


def test_delayed_read_after_replacement(tmp_path: Path) -> None:
    """Inspecting a file does not bind its executables or follow later renames."""
    path, other = tmp_path / "water.pt2", tmp_path / "next.pt2"
    package.write(path, _manifest("original"), (b"A", b"B"))
    package.write(other, _manifest("replacement"), (b"C", b"D"))
    with package.open_package(path) as pinned:
        first, second = pinned.info.entries
        with pinned.open_member(first.program) as previous:
            assert previous.read() == b"A"
        other.replace(path)
        assert package.inspect(path).identity == "replacement"
        with pytest.raises(ValueError, match=r"original.*replacement"):
            package.open_package(path, expected=pinned.info.identity)
        with pinned.open_member(second.program) as delayed:
            assert delayed.read() == b"B"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("duplicate", "Duplicate deployment field"),
        ("missing", "missing program"),
        ("size", "Invalid or missing program"),
        ("target", "single|one device"),
        ("output", "Inconsistent definitions"),
        ("geometry", "frame signature"),
        ("pme", "Invalid PME"),
    ],
)
def test_reject_malformed_declaration(tmp_path: Path, change: str, error: str) -> None:
    """A malformed secondary entry invalidates the package before any binding."""
    manifest = _manifest("water")
    first, second = manifest.entries
    if change == "size":
        second = replace(second, size=2)
    if change == "target":
        second = replace(second, device="cuda")
    if change == "output":
        second = replace(second, outputs=(replace(second.outputs[0], axes=("atom",)),))
    if change == "geometry":
        second = replace(second, inputs=second.inputs[::-1])
    if change == "pme":
        method = {"source": "fixed", "method": "pme", "spacing": True, "order": 4}
        manifest = replace(manifest, periodic=(method,))
    manifest = replace(manifest, entries=(first, second))
    text = json.dumps(package.as_record(manifest))
    if change == "duplicate":
        text = '{"identity":"different",' + text[1:]
    path = tmp_path / "invalid.pt2"
    with ZipFile(path, "w") as archive:
        archive.writestr("model/extra/deepmd.json", text)
        archive.writestr(f"model/{first.program}", b"A")
        if change != "missing":
            archive.writestr(f"model/{second.program}", b"B")
    with pytest.raises(ValueError, match=error):
        package.inspect(path)


@pytest.mark.parametrize("scale", [(0.25,), (False, False), (0.25, float("nan"))])
def test_virtual_sites_require_one_scale_per_element(
    tmp_path: Path, scale: tuple[float, ...]
) -> None:
    info = _manifest("magnetic")
    spin = package.TensorSpec("spin", "float64", ("atom", "xyz"), "μB")
    entry = info.entries[0]
    info = replace(
        info,
        entries=(replace(entry, inputs=(*entry.inputs, spin)),),
        spin_scheme="virtual",
        virtual_scale=(0.25, 0.0),
    )
    control = tmp_path / "spin.pt2"
    package.write(control, info, (b"A",))
    assert package.inspect(control).virtual_scale == (0.25, 0.0)
    path = tmp_path / "invalid.pt2"
    record = package.as_record(info)
    record["virtual_scale"] = scale
    with ZipFile(path, "w") as archive:
        archive.writestr("model/extra/deepmd.json", json.dumps(record))
        archive.writestr(f"model/{entry.program}", b"A")
    with pytest.raises(ValueError, match="one finite virtual-site scale"):
        package.inspect(path)
