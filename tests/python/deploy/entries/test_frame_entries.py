# SPDX-License-Identifier: LGPL-3.0-or-later
"""Complete installed frame operations and generated scalar readouts."""

from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)
from zipfile import (
    ZipFile,
)

import pytest
import torch

from deepmd import (
    deploy,
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
)
from deepmd.deploy.package import (
    open_package,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    mesh_dims_of_cells,
)
from deepmd.execution.compile import aoti as compilers
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
    torch_operators_only,
)
from deepmd.execution.runtime import native as _library
from tests.cases.compositions.long_range import (
    _fused_config,
    _perturbed_model,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
    activate_blocks,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    declare_local_geometry,
)


@pytest.mark.parametrize(
    "device_name",
    [
        pytest.param("cpu", marks=pytest.mark.native_cpu_ci),
        pytest.param("cuda:0", marks=pytest.mark.cuda_default_ci),
    ],
)
@pytest.mark.parametrize("learned_timestep", [False, True])
def test_frame_energy(
    device_name: str,
    learned_timestep: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A learned timestep changes the readout, leaving the same descriptor."""
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        monkeypatch.delenv("DP_CUDA_INFER", raising=False)
    if not has_op("dpa4c_graph_compress", device, allow_composite=False):
        pytest.skip(f"requires native operators on {device_name}")
    target = execution.Target(device)
    config = _compressed_config()
    config["fitting_net"]["resnet_dt"] = learned_timestep
    model = build(config).to(device).eval()
    request = execution.Request(("energy", "force", "virial", "atom_virial"))
    frames = AtomicFrames(
        torch.tensor(
            [[[0, 0, 0], [1.25, 0, 0], [0, 1, 0]]], dtype=torch.float64, device=device
        ),
        torch.tensor([0, 1, -1], device=device),
    )
    reference = execution.bind(model, request, target)(frames)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("A complete installed entry must not start generation")

    if not learned_timestep:
        monkeypatch.setattr(compilers, "compile_program", unexpected)
        monkeypatch.setattr(torch.export, "export", unexpected)
        monkeypatch.setattr(torch.jit, "script", unexpected)
    entries = ((request, target),)
    candidates = execution.Target(device, "candidates")
    if device.type == "cuda" and not learned_timestep:
        entries += ((request, candidates),)
    artifact = deploy.freeze(
        model,
        tmp_path / "model.pt2",
        entries=entries,
        compression="required",
    )
    with ZipFile(artifact.path) as archive:
        programs = [key for key in archive.namelist() if "/programs/" in key]
        assert len(programs) == (2 if learned_timestep else 0)
    library = _library.load()
    with open_package(artifact.path) as package:
        forces = deploy.load(
            package, request=execution.Request(("force",)), target=target
        )
        with patch.object(library, "dp_submit", wraps=library.dp_submit) as submit:
            retained = forces(frames)["force"][0, :2]
            submit.assert_called_once()
    # A slice may outlive the native result's other views and its session.
    torch.testing.assert_close(
        retained, reference["force"][0, :2], rtol=1e-5, atol=1e-5
    )
    for entry in artifact.info.entries:
        if learned_timestep:
            assert entry.operators == (
                "dpa4c_graph_compress",
                "dpa4c_graph_compress_backward",
            )
        else:
            assert entry.operator == "dpa4c_frames"
            assert entry.constants == artifact.info.entries[0].constants
            assert {item.device for item in entry.constants} == {"cpu", device.type}
    loaded = deploy.load(artifact.path, request=request, target=target)
    if device.type == "cuda" and not learned_timestep:
        # Wide frames contain the same pair in distant slots. The thin axis
        # admits multiple self images. The other axes cross bin boundaries.
        positions = frames.positions.new_full((2, 8192, 3), torch.nan)
        types = frames.atom_types.new_full((2, 8192), -1)
        slots = [1, -1]
        positions[:, slots] = frames.positions[:, :2]
        positions[1, -1, 0] = 14.75
        types[:, slots] = frames.atom_types[:2]
        box = positions.new_tensor([[16, 0, 0], [2, 18, 0], [0, 0, 1.75]])
        for cell in (None, box):
            wide = AtomicFrames(positions, types, pbc=cell is not None, cell=cell)
            pair = AtomicFrames(
                positions[:, slots], types[:, slots], pbc=cell is not None, cell=cell
            )
            actual, expected = loaded(wide), loaded(pair)
            for name in request.outputs:
                value = actual[name]
                if name in ("force", "atom_virial"):
                    value = value[:, slots]
                torch.testing.assert_close(value, expected[name], rtol=1e-5, atol=1e-5)

    result = loaded(frames)
    for name in request.outputs:
        torch.testing.assert_close(result.valid(name), reference.valid(name))
        torch.testing.assert_close(result[name], reference[name], rtol=1e-5, atol=1e-5)

    if len(entries) == 2:
        external = deploy.load(artifact.path, request=request, target=candidates)
        # A retained shell may lose every live edge as the positions change.
        # Rebuilding the empty shell must give the same result.
        shell = build_candidates(frames, model.get_rcut())
        isolated = AtomicFrames(frames.positions * 10, frames.atom_types)
        empty = build_candidates(isolated, model.get_rcut())
        for batch, (offsets, source, shifts) in (
            (frames, shell),
            (isolated, shell),
            (isolated, empty),
        ):
            got = external(batch, offsets=offsets, source=source, image_shifts=shifts)
            expected = loaded(batch)
            for name in request.outputs:
                torch.testing.assert_close(got.valid(name), expected.valid(name))
                torch.testing.assert_close(
                    got[name], expected[name], rtol=1e-5, atol=1e-5
                )


@pytest.mark.cuda_default_ci
def test_magnetic_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A reused candidate entry reads the current spin, image geometry and masks."""
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or not has_op(
        "dpa4c_frames", device, allow_composite=False
    ):
        pytest.skip("requires the native CUDA frame operator")
    monkeypatch.delenv("DP_CUDA_INFER", raising=False)
    config = _compressed_config(32)
    config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    config["descriptor"].update(spin_mode="exchange", n_blocks=2, rcut=[3.0, 2.0])
    model = build(config).to(device).eval()
    with torch.no_grad():
        model.get_descriptor().spin.spin_gate.fill_(1.0)
        activate_blocks(model.get_descriptor())
    request = execution.Request((*ENERGY, "force_mag"))
    target = execution.Target(device, "candidates")
    artifact = deploy.freeze(
        model,
        tmp_path / "spin.pt2",
        entries=((request, target),),
        compression="required",
    )
    assert all(entry.operator == "dpa4c_frames" for entry in artifact.info.entries)
    evaluate = deploy.load(artifact.path, request=request, target=target)
    with torch_operators_only():
        reference = execution.bind(model, request, execution.Target(device))

    positions = torch.tensor(
        [[[0.1, 0.2, 0.3], [1.4, 0.3, 0.4], [4.7, 1.1, 0.3], [3.2, 2.5, 0.6]]],
        dtype=torch.float64,
        device=device,
    )
    types = torch.tensor([[0, 1, 0, 1]], device=device)
    spin = positions.new_tensor(
        [[[0.1, 0.2, 0.4], [0.2, -0.5, 0.7], [-0.7, 0.3, 0.4], [0.4, 0.1, 0.3]]]
    )
    cell = positions.new_tensor([5.5, 6.0, 7.0]).diag()[None]

    def submit(radius: float) -> tuple[AtomicFrames, ModelOutputs, int]:
        frames = AtomicFrames(
            positions, types, cell=cell, pbc=True, conditions={"spin": spin}
        )
        offsets, source, shifts = build_candidates(frames, radius)
        actual = evaluate(frames, offsets=offsets, source=source, image_shifts=shifts)
        return frames, actual, source.numel()

    cutoff = model.get_rcut()

    def check(radius: float = cutoff) -> tuple[ModelOutputs, int]:
        frames, actual, edges = submit(radius)
        with torch_operators_only():
            expected = reference(frames)
        for name in request.outputs:
            torch.testing.assert_close(actual.valid(name), expected.valid(name))
            torch.testing.assert_close(
                actual[name], expected[name], rtol=1e-5, atol=1e-5
            )
        return actual, edges

    native = torch.cuda.get_allocator_backend() == "native"

    def live_pools() -> set[tuple[int, int]]:
        if not native:
            return set()
        # Retired pools may still reserve inactive segments in the allocator.
        return {
            segment["segment_pool_id"]
            for segment in torch.cuda.memory_snapshot(include_traces=False)
            if segment["device"] == device.index
            and segment["segment_pool_id"] != (0, 0)
            and segment["allocated_size"]
        }

    original = live_pools()
    stream = torch.cuda.Stream(device=device)
    other = torch.cuda.Stream(device=device)
    reader = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with evaluate, torch.cuda.stream(stream):
        warm, edges = check()
        force = warm["force_mag"].clone()
        validity = warm.valid("force_mag").clone()
        # Share the inputs. The session orders the next producer after capture.
        other.wait_stream(stream)
        _, first, _ = submit(cutoff)
        reader.wait_stream(stream)
        captured = live_pools() - original
        with torch.cuda.stream(other):
            spin.record_stream(other)
            spin = spin * -0.5
            changed, _ = check()
            assert not torch.allclose(force, changed["force_mag"])
            if native:
                assert captured and live_pools() - original == captured
        stream.wait_stream(other)

        # A wider search changes only edge capacity. Smaller prefixes reuse it.
        radius = cutoff + 2.0
        _, wider = check(radius)
        assert wider > edges
        assert not live_pools() - original
        check(radius)
        expanded = live_pools() - original
        if native:
            assert expanded and expanded.isdisjoint(captured)
        cell[:, 0, 0] += 0.4
        moved, _ = check()
        assert not torch.allclose(changed["force_mag"], moved["force_mag"])
        types[0, 1] = 0
        check()
        types[0, 0] = -1
        positions[0, 0] = spin[0, 0] = torch.nan
        masked, shorter = check()
        assert shorter < wider
        assert not torch.equal(validity, masked.valid("force_mag"))
        assert live_pools() - original == expanded

        # Removing the vacant slot changes the atom extent at fixed edge count.
        positions, types, spin = positions[:, 1:], types[:, 1:], spin[:, 1:]
        _, compact = check()
        assert compact == shorter
        assert not live_pools() - original
        final, _ = check()
        torch.testing.assert_close(
            final["force_mag"], masked["force_mag"][:, 1:], rtol=1e-5, atol=1e-5
        )
        if native:
            last = live_pools() - original
            assert last and last.isdisjoint(expanded | captured)

    assert not live_pools() - original
    with torch.cuda.stream(reader):
        torch.testing.assert_close(first.valid("force_mag"), validity)
        torch.testing.assert_close(first["force_mag"], force, rtol=1e-5, atol=1e-5)


@pytest.mark.cuda_default_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_charged_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """A fixed-state projection follows both the cell and its discrete PME grid."""
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or not has_op(
        "dpa4c_frames", device, allow_composite=False
    ):
        pytest.skip("requires the native CUDA frame operator")
    monkeypatch.delenv("DP_CUDA_INFER", raising=False)
    config = _fused_config("les", periodic=True)
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["long_range"].update(
        charge_constraint={"source": "charge_spin"}, pme_spacing=1.2
    )
    model = _perturbed_model(config).to(device)
    model.atomic_model.long_range.use_mesh_evaluation()
    request = execution.Request(ENERGY)
    target = execution.Target(device, "candidates", geometry_dtype=dtype)
    artifact = deploy.freeze(
        model,
        tmp_path / "charge.pt2",
        entries=((request, target),),
        compression="required",
        charge_spin=(1, 2),
    )
    assert all(entry.operator == "dpa4c_frames" for entry in artifact.info.entries)
    evaluate = deploy.load(artifact.path, request=request, target=target)
    assert evaluate.entry(True).inputs[2].dtype == "float64"
    with torch_operators_only():
        reference = execution.bind(
            model, request, execution.Target(device, geometry_dtype=dtype)
        )
    positions = torch.tensor(
        [[[0.1, 0.3, 0.5], [1.3, 0.2, 0.3], [8.9, 2.0, 0.1], [8.6, 0.3, 0.2]]],
        dtype=dtype,
        device=device,
    )
    types = torch.tensor([[0, 1, 0, 1]], device=device)
    base = positions.new_tensor(
        [[[9.6, 0, 0], [0.8, 11, 0], [-0.5, 0.6, 13]]], dtype=torch.float64
    )
    state = types.new_tensor([[1, 2]])

    start, nearby, across = 1.01, 1.015, 1.0
    initial, same, different = mesh_dims_of_cells(
        torch.cat([scale * base for scale in (start, nearby, across)]),
        model.atomic_model.long_range.mesh_spacing(),
    )
    assert initial == same and initial != different

    def check(scale: float | None) -> dict[str, torch.Tensor]:
        box = None if scale is None else scale * base
        frames = AtomicFrames(positions, types, cell=box, pbc=box is not None)
        offsets, source, shifts = build_candidates(frames, model.get_rcut())
        actual = evaluate(frames, offsets=offsets, source=source, image_shifts=shifts)
        charged = AtomicFrames(
            positions,
            types,
            cell=box,
            pbc=box is not None,
            conditions={"charge_spin": state},
        )
        with torch_operators_only():
            expected = reference(charged)
        for name in request.outputs:
            torch.testing.assert_close(
                actual[name], expected[name], rtol=1e-5, atol=1e-5
            )
        return {name: actual[name] for name in request.outputs}

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    def active_pools() -> set[tuple[int, int]]:
        stats = torch.cuda.memory_stats_as_nested_dict(device)
        pools = stats["reserved_bytes_by_private_pools"]
        return {key for key, sizes in pools.items() if sizes["all"]["current"]}

    original = active_pools()
    with evaluate.package, torch.cuda.stream(stream):
        check(None)
        check(None)
        check(None)
        cluster = active_pools() - original
        retained = check(start)
        snapshot = {name: value.clone() for name, value in retained.items()}
        # A second session fills the FFT plan cache between warmup and capture.
        lengths = base.new_tensor([13, 15, 17, 20])
        cells = base.repeat(16, 1, 1)
        cells[:, 0, 0], cells[:, 1, 1] = torch.cartesian_prod(lengths, lengths).T
        batch = AtomicFrames(
            positions.repeat(16, 1, 1), types.repeat(16, 1), cell=cells, pbc=True
        )
        offsets, source, shifts = build_candidates(batch, model.get_rcut())
        other = deploy.load(artifact.path, request=request, target=target)
        with other.package:
            other(batch, offsets=offsets, source=source, image_shifts=shifts)
        check(start)
        for scale in (nearby, across, across, 1.4, 1.4, start, start):
            check(scale)
            for name, value in retained.items():
                torch.testing.assert_close(value, snapshot[name], rtol=0, atol=0)
            if scale == nearby and torch.cuda.get_allocator_backend() == "native":
                assert cluster and active_pools() - original - cluster

    local = declare_local_geometry(artifact.path)
    frames = AtomicFrames(positions, types, cell=base.to(dtype), pbc=True)
    offsets, source, shifts = build_candidates(frames, model.get_rcut())
    with deploy.load(local, request=request, target=target) as frozen:
        with pytest.raises(ValueError, match="DPA4C periodic method"):
            frozen(frames, offsets=offsets, source=source, image_shifts=shifts)


@pytest.mark.parametrize(
    "device_name",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_ci),
        pytest.param("cuda:0", marks=pytest.mark.cuda_default_ci),
    ],
)
def test_native_spin_conditions(tmp_path: Path, device_name: str) -> None:
    """A batched NiO program preserves per-frame and shared condition axes."""
    from tests.cases.data import (
        nio,
    )
    from tests.cases.model_inputs.dpa4c import (
        activate_charge_projection,
        native_spin_config,
    )
    from tests.support.deployment.artifacts.responses import (
        assert_energy_response,
    )

    if device_name.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_name)
    config = native_spin_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    config["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    model = build(config).eval()
    activate_charge_projection(model)
    with torch.no_grad():
        model.get_descriptor().spin.spin_gate.fill_(1.0)
    model.to(device)
    outputs = (*ENERGY, "force_mag")
    request = execution.Request(outputs)
    target = execution.Target(device)
    artifact = deploy.freeze(
        model,
        tmp_path / "conditions.pt2",
        entries=((request, target),),
        compression="off",
    )
    assert artifact.info.spin_scheme == "native"
    assert artifact.info.compression is None
    evaluate = deploy.load(
        artifact.path, request=request, target=target, expected=artifact.identity
    )
    xyz = torch.as_tensor(nio.COORDS, device=device).repeat(2, 1, 1)
    types = torch.as_tensor(nio.ATYPES, device=device, dtype=torch.int64).repeat(2, 1)
    cell = xyz.new_tensor(nio.CELL).reshape(1, 3, 3).repeat(2, 1, 1)
    shared = {
        "spin": xyz.new_tensor(nio.SPINS[0]),
        "fparam": xyz.new_tensor([0.3, -0.2]),
        "aparam": xyz.new_tensor([0.1, -0.4, 0.7, -0.3, 0.5, 0.2]).reshape(6, 1),
        "charge_spin": torch.tensor([0, 1], device=device),
    }
    expanded = {
        key: value.expand(2, *value.shape).clone() for key, value in shared.items()
    }
    entry = evaluate.entry(True)
    session = (
        evaluate.package.native_program().bind(entry, device)
        if device.type == "cuda"
        else None
    )

    def submit(**inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        assert session is not None
        return session([inputs[slot.name] for slot in entry.arguments], outputs)

    baseline = evaluate(
        AtomicFrames(xyz, types, pbc=True, cell=cell, conditions=expanded)
    )
    first = {name: baseline[name][0].clone() for name in outputs}
    for field in ("geometry", "charge_spin", "fparam", "aparam"):
        positions = xyz.clone()
        conditions = {name: value.clone() for name, value in expanded.items()}
        if field == "geometry":
            positions[1, 0, 0] += 0.2
        elif field == "charge_spin":
            conditions[field][1] = conditions[field].new_tensor([1, 4])
        else:
            conditions[field][1, 0] += 1
        frames = AtomicFrames(
            positions, types, pbc=True, cell=cell, conditions=conditions
        )
        result = evaluate(frames)
        expected = forward_graph(
            model, positions, types, box=cell, do_atomic_virial=True, **conditions
        )
        assert_energy_response(result, expected, outputs, atol=1e-9, rtol=1e-9)
        assert abs(expected["energy"][0] - expected["energy"][1]) > 1e-6
        if session is not None:
            native = submit(
                positions=positions, atom_types=types, cell=cell, **conditions
            )
            for name in outputs:
                torch.testing.assert_close(
                    native[name], result[name], atol=1e-9, rtol=1e-9
                )
        for name in outputs:
            torch.testing.assert_close(
                result[name][0], first[name], atol=1e-9, rtol=1e-9
            )
        for index in range(2):
            single = evaluate(frames.take(slice(index, index + 1)))
            for name in outputs:
                torch.testing.assert_close(
                    single[name][0], result[name][index], atol=1e-9, rtol=1e-9
                )
        if field == "geometry":
            for values in (
                shared,
                {k: v for k, v in shared.items() if k != "charge_spin"},
            ):
                batch = AtomicFrames(
                    positions, types, cell=cell, pbc=True, conditions=values
                )
                assert_energy_response(
                    evaluate(batch), expected, outputs, atol=1e-9, rtol=1e-9
                )

    if session is None:
        return
    # The Python loader expands shared conditions before submission. Only
    # charge_spin can omit the frame axis in a batched SDK call.
    inputs = {"positions": xyz, "atom_types": types, "cell": cell, **expanded}
    broadcast = submit(**(inputs | {"charge_spin": shared["charge_spin"]}))
    for name in outputs:
        torch.testing.assert_close(
            broadcast[name], baseline[name], atol=1e-9, rtol=1e-9
        )
    for name in ("spin", "fparam", "aparam"):
        with pytest.raises(ValueError, match=name):
            submit(**(inputs | {name: shared[name]}))

    vacant = {
        "positions": xyz[:, :1],
        "atom_types": types.new_full((2, 1), -1),
        "cell": cell,
        "spin": expanded["spin"][:, :1],
        "aparam": expanded["aparam"][:, :1],
        "charge_spin": shared["charge_spin"],
    }
    for width in (0, 1, 3):
        with pytest.raises(ValueError, match="fparam"):
            submit(**vacant, fparam=xyz.new_zeros(2, width))
    empty = submit(**vacant, fparam=expanded["fparam"])
    for name in outputs:
        assert not empty[name].count_nonzero()
