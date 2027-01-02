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
import torch

from deepmd.deploy import manifest as declaration
from deepmd.deploy import (
    package,
)
from deepmd.deploy.loader import (
    load,
    select_entries,
)
from deepmd.execution import (
    Request,
    Target,
)

pytestmark = pytest.mark.cpu_ci


def _manifest(identity: str) -> declaration.Manifest:
    """Two members with distinct bytes expose reads from a replacement file."""
    inputs = declaration.frame_inputs("float64", periodic=False)
    outputs = (declaration.TensorSpec("energy", "float64", (), "eV"),)
    entries = tuple(
        declaration.Entry(
            entry_id=name,
            device="cpu",
            boundary="open",
            layout="padded",
            frame_count=0,
            slot_count=0,
            inputs=inputs,
            outputs=outputs,
            program=f"data/deepmd/programs/{name}.pt2",
            size=1,
            torch_version="2.13.0",
        )
        for name in ("first", "second")
    )
    return declaration.Manifest(identity, "water", ("O", "H"), 4.0, entries)


def test_delayed_read_after_replacement(tmp_path: Path) -> None:
    """Inspecting a file does not bind its executables or follow later renames."""
    path, other = tmp_path / "water.pt2", tmp_path / "next.pt2"
    package.write(path, _manifest("original"), (b"A", b"B"))
    package.write(other, _manifest("replacement"), (b"C", b"D"))
    original = path.stat()
    with package.open_package(path) as pinned:
        first, second = pinned.info.entries
        with pinned.open_member(first.program) as previous:
            assert previous.read() == b"A"
        other.replace(path)
        assert package.inspect(path).identity == "replacement"
        assert pinned.source_file.identity == (original.st_dev, original.st_ino)
        assert pinned.source_file.entry == path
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
        ("independent_points", "boolean for independent_points"),
        ("intensive", "boolean intensive"),
        ("energy_average", "property output"),
        ("output", "Inconsistent definitions"),
        ("geometry", "frame signature"),
        ("narrow_mesh_cell", "frame signature"),
        ("wide_local_cell", "frame signature"),
        ("pme", "Invalid PME"),
        ("channels", "Invalid PME"),
        ("fixed", "int64 address"),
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
    if change == "independent_points":
        manifest = replace(manifest, independent_points=1)
    if change == "intensive":
        manifest = replace(manifest, output_kind="property", intensive=1)
    if change == "energy_average":
        manifest = replace(manifest, output_kind="ener", intensive=True)
    if change == "output":
        second = replace(second, outputs=(replace(second.outputs[0], axes=("atom",)),))
    if change == "geometry":
        second = replace(second, inputs=second.inputs[::-1])
    if change in ("narrow_mesh_cell", "wide_local_cell"):
        inputs = declaration.frame_inputs(
            "float32",
            periodic=True,
            cell_dtype="float32" if change == "narrow_mesh_cell" else "float64",
        )
        second = replace(second, boundary="periodic", inputs=inputs)
        if change == "narrow_mesh_cell":
            method = {
                "source": "pme",
                "method": "pme",
                "spacing": 1.0,
                "order": 4,
                "channels": 1,
            }
            manifest = replace(manifest, periodic=(method,))
    if change in ("pme", "channels"):
        method = {"source": "fixed", "method": "pme", "spacing": 1.0, "order": 4}
        if change == "pme":
            method.update(spacing=True, channels=1)
        manifest = replace(manifest, periodic=(method,))
    if change == "fixed":
        method = {
            "source": "fixed",
            "method": "fixed",
            "k_max": 1.0,
            "bounds": [2**32, 2**32, 1],
        }
        manifest = replace(manifest, periodic=(method,))
    manifest = replace(manifest, entries=(first, second))
    text = json.dumps(declaration.as_record(manifest))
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
    spin = declaration.TensorSpec("spin", "float64", ("atom", "xyz"), "μB")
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
    record = declaration.as_record(info)
    record["virtual_scale"] = scale
    with ZipFile(path, "w") as archive:
        archive.writestr("model/extra/deepmd.json", json.dumps(record))
        archive.writestr(f"model/{entry.program}", b"A")
    with pytest.raises(ValueError, match="one finite virtual-site scale"):
        package.inspect(path)


def test_point_declarations(tmp_path: Path) -> None:
    """A query row has its own width, independent of the atom count."""
    info = replace(_manifest("points"), type_map=("O", "H", "X"))
    entry = info.entries[0]
    grid = declaration.TensorSpec("grid", "float64", ("point", "xyz"), "Å")
    density = declaration.TensorSpec(
        "density", "float64", ("point",), None, validity="valid:density"
    )
    points = replace(entry, inputs=(*entry.inputs, grid), outputs=(density,))
    path = tmp_path / "points.pt2"
    package.write(path, replace(info, entries=(points,)), (b"A",))
    loaded = package.inspect(path).entries[0]
    assert loaded.arguments == points.inputs
    assert loaded.outputs == (density,)
    assert loaded.outputs[0].shape(2, 3, 5) == (2, 5)

    candidates = declaration.frame_inputs("float64", periodic=False, candidates=True)
    mixed = replace(density, axes=("atom", "point"))
    reduction = replace(density, contributors="contributors:density")
    for invalid, error in (
        (replace(points, inputs=entry.inputs), "grid input"),
        (replace(points, outputs=(mixed,)), "single row axis"),
        (replace(points, outputs=(reduction,)), "frame reduction"),
        (
            replace(
                points, layout="candidates", inputs=(*candidates, grid), edge_count=0
            ),
            "padded entry",
        ),
    ):
        package.write(path, replace(info, entries=(invalid,)), (b"A",))
        with pytest.raises(ValueError, match=error):
            package.inspect(path)


@pytest.mark.parametrize("widths", [(3,), (0, 3)])
def test_selected_joint_request(tmp_path: Path, widths: tuple[int, ...]) -> None:
    """Identical row signatures do not make candidate and selected calls equivalent."""
    info = _manifest("rows")
    first, second = info.entries
    rows = declaration.frame_inputs("float64", periodic=False, candidates=True)
    force = declaration.TensorSpec("force", "float64", ("atom", "xyz"), "eV/Å")
    candidates = replace(
        first,
        layout="candidates",
        inputs=rows,
        edge_count=0,
        outputs=(*first.outputs, force),
    )
    selected = replace(
        second, layout="selected", inputs=rows, edge_count=0, neighbor_slots=widths
    )
    path = tmp_path / "rows.pt2"
    info = replace(info, entries=(candidates, selected), bounded_neighbors=True)
    package.write(path, info, (b"A", b"B"))
    target = Target(torch.device("cpu"), "selected")
    energy = Request(("energy",))
    joint = Request(("energy", "force"))
    with load(path, request=energy, target=target) as evaluate:
        assert evaluate.entry(False) == selected
        assert set(evaluate.input_specs) == {
            "frames",
            "offsets",
            "source",
            "image_shifts",
        }
        with pytest.raises(ValueError, match=r"joint.*selected"):
            load(evaluate.package, request=joint, target=target)
        external = replace(target, layout="candidates")
        assert select_entries(evaluate.package.info, joint, external) == (candidates,)


def test_invalid_selected_declarations(tmp_path: Path) -> None:
    info = replace(_manifest("slots"), bounded_neighbors=True)
    path = tmp_path / "slots.pt2"
    rows = declaration.frame_inputs("float64", periodic=False, candidates=True)
    entry = replace(
        info.entries[0],
        layout="selected",
        inputs=rows,
        edge_count=0,
        neighbor_slots=(1, 2),
    )
    ranked = declaration.frame_inputs(
        "float64", periodic=False, candidates=True, stable_ids=True
    )
    for invalid, error in (
        (replace(entry, layout="candidates"), "neighbor_slots"),
        (replace(entry, inputs=ranked), "frame signature"),
        (replace(entry, inputs=rows[:-1]), "frame signature"),
        (replace(entry, edge_count=3), "dimensions"),
        (replace(entry, neighbor_slots=None), "neighbor_slots"),
        (replace(entry, neighbor_slots=(0, 0)), "neighbor_slots"),
        (replace(entry, neighbor_slots=(1, 2, 3)), "neighbor_slots"),
        (replace(entry, neighbor_slots=(-1, 2)), "neighbor_slots"),
        (replace(entry, neighbor_slots=(True, 1)), "neighbor_slots"),
        (replace(entry, neighbor_slots=(2**63 - 1, 1)), "neighbor_slots"),
    ):
        package.write(path, replace(info, entries=(invalid,)), (b"A",))
        with pytest.raises(ValueError, match=error):
            package.inspect(path)
    unbounded = replace(info, entries=(entry,), bounded_neighbors=False)
    package.write(path, unbounded, (b"A",))
    with pytest.raises(ValueError, match="bounded physical neighbors"):
        package.inspect(path)


def test_fixed_state_is_not_an_installed_argument(tmp_path: Path) -> None:
    """Keep the fixed charge constraint when the installed kernel omits it."""
    info = _manifest("fixed")
    entry = info.entries[0]
    charge = declaration.TensorSpec(
        "charge_spin",
        "int64",
        (2,),
        "1",
        fixed_values=(0, 1),
        index_ranges=((-100, 100), (0, 100)),
    )
    member = "data/deepmd/constants/0.bin"
    installed = replace(
        entry,
        inputs=(*entry.inputs, charge),
        program=None,
        size=0,
        operator="potential",
        constants=(declaration.Constant(member, "float32", (1,), "cpu"),),
    )
    path = tmp_path / "fixed.pt2"
    package.write(
        path,
        replace(info, entries=(installed,)),
        (None,),
        constants={bytes(4): member},
    )
    loaded = package.inspect(path).entries[0]
    assert loaded.conditions == (charge,)
    assert loaded.arguments == entry.inputs
    assert loaded.requires_native and loaded.operators is None
    for invalid in (
        replace(installed, operators=("dependency",)),
        replace(installed, program=entry.program),
        replace(entry, constants=installed.constants),
    ):
        package.write(
            path,
            replace(info, entries=(invalid,)),
            (b"A" if invalid.program else None,),
            constants={bytes(4): member},
        )
        with pytest.raises(ValueError, match=r"installed function|missing program"):
            package.inspect(path)


def test_default_must_fit_declared_precision(tmp_path: Path) -> None:
    info = _manifest("overflow")
    entry = info.entries[0]
    for dtype in ("float64", "float32"):
        field = declaration.TensorSpec(
            "fparam", dtype, (1,), "1", default_values=(1e40,)
        )
        program = replace(entry, inputs=(*entry.inputs, field))
        package.write(tmp_path / dtype, replace(info, entries=(program,)), (b"A",))
    assert package.inspect(tmp_path / "float64").default_values["fparam"] == (1e40,)
    with pytest.raises(ValueError, match="fparam"):
        package.inspect(tmp_path / "float32")


def test_joint_selection_in_declaration_order() -> None:
    """Remove all strict supersets before breaking ties between alternatives."""
    info = _manifest("order")
    first, second = info.entries
    a = declaration.TensorSpec("aparam", "float64", ("atom", 1), "1")
    b = declaration.TensorSpec("fparam", "float64", (1,), "1")
    grid = declaration.TensorSpec("grid", "float64", ("point", "xyz"), "Å")
    inputs = first.inputs
    first = replace(first, inputs=(*inputs, a, b))
    second = replace(second, inputs=(*inputs, grid))
    third = replace(first, entry_id="third", inputs=(*inputs, b))
    info = replace(info, entries=(first, second, third))
    target = Target(torch.device("cpu"))
    assert select_entries(info, Request(("energy",)), target) == (second,)
    with pytest.raises(ValueError, match="joint"):
        select_entries(info, Request(("force", "energy")), target)


def test_geometry_precision_filters_joint_requests(tmp_path: Path) -> None:
    """An explicit precision restricts the entire request before tie breaking."""
    path = tmp_path / "precision.pt2"
    info = _manifest("precision")
    first, second = info.entries
    force = declaration.TensorSpec("force", "float64", ("atom", "xyz"), "eV/Å")
    first = replace(first, outputs=(*first.outputs, force))
    second = replace(second, inputs=declaration.frame_inputs("float32", periodic=False))
    package.write(path, replace(info, entries=(first, second)), (b"A", b"B"))
    target = Target(torch.device("cpu"))
    single = replace(target, geometry_dtype=torch.float32)
    energy = Request(("energy",))
    joint = Request(("energy", "force"))
    with load(path, request=energy, target=target) as default:
        assert default.entry(False) == first
        with load(default.package, request=energy, target=single) as explicit:
            assert explicit.entry(False) == second
        with pytest.raises(ValueError, match="float32"):
            load(default.package, request=joint, target=single)
        double = replace(target, geometry_dtype=torch.float64)
        assert select_entries(default.package.info, joint, double) == (first,)
        with pytest.raises(ValueError, match="float32"):
            load(default.package, request=Request(("force",)), target=single)


def test_undeclared_difference_step_is_rejected() -> None:
    request = Request(("energy",), hvp_method="finite_difference", step=0.1)
    with pytest.raises(ValueError, match="step"):
        select_entries(_manifest("exact"), request, Target(torch.device("cpu")))


def test_program_copy_follows_archive_ownership(tmp_path: Path) -> None:
    path = tmp_path / "water.pt2"
    package.write(path, _manifest("water"), (b"A", b"B"))
    request = Request(("energy",))
    target = Target(torch.device("cpu"))
    with load(path, request=request, target=target) as owner:
        with load(owner.package, request=request, target=target) as borrowed:
            copy = borrowed.package.program_path(borrowed.entry(False).program)
        assert copy.read_bytes() == b"A"
    assert not copy.exists()
