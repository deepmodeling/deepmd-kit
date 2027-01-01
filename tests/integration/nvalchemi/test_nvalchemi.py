# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed graph inference and dynamics with the NVIDIA ALCHEMI Toolkit."""

from __future__ import (
    annotations,
)

import copy
import logging
from dataclasses import (
    replace,
)
from itertools import (
    pairwise,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

pytest.importorskip("nvalchemi")
from ase import (
    Atoms,
)
from nvalchemi.data import (
    AtomicData,
    Batch,
)
from nvalchemi.dynamics import (
    FIRE2,
    NPT,
    ConvergenceHook,
    FusedStage,
    LBFGSVariableCell,
    NVTLangevin,
)
from nvalchemi.hooks import (
    HookContext,
)
from nvalchemi.models.dftd3 import (
    DFTD3ModelWrapper,
)
from nvalchemi.neighbors import (
    compute_neighbors,
)

from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    is_nv_available,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.communication import (
    Domain,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.export.serialization import (
    export_model_record,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.graph.inputs import (
    graph_inputs,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    GraphRequest,
)
from deepmd.infer.graph.replay import (
    GraphSession,
)
from deepmd.integrations.ase import (
    DP,
)
from deepmd.integrations.nvalchemi import (
    DeePMDModelWrapper,
)
from deepmd.integrations.nvalchemi.matrix_graph import (
    GraphBatch,
    MatrixGraph,
)

from ...cases.models.canonical import (
    _CONFIG,
    _model,
)
from ...cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from ...cases.models.dpa4c import (
    _compressed_config,
)
from ...cases.models.long_range import _config as long_range_config
from ...cases.models.water_model import (
    _config,
    _write_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.deepmd, "nv_matrix_to_canonical_into"),
    reason="requires the PT operator library",
)
_CUDA_NV = is_nvidia(env.DEVICE) and is_nv_available(env.DEVICE)
_TEST_DEVICE = env.DEVICE if _CUDA_NV else torch.device("cpu")
_CUDA = pytest.mark.skipif(
    not _CUDA_NV,
    reason="CUDA compact graphs require CUDA and Warp CUDA support",
)
_CELL = np.array([[8.7, 0.0, 0.0], [-0.7, 8.5, 0.0], [0.9, 1.4, 8.9]])
_COORD = np.array(
    [
        [0.2, 0.3, 0.7],
        [1.3, 1.4, 1.6],
        [1.7, 2.8, 3.1],
        [2.6, 1.4, 2.5],
        [3.2, 4.8, 3.5],
    ]
)


def _batch(
    model: DeePMDModelWrapper,
    *sizes: int,
    cluster: int | None = None,
    dtype: torch.dtype = torch.float64,
) -> Batch:
    samples = []
    for n in sizes:
        atoms = Atoms("OHOHH"[:n], positions=_COORD[:n], cell=_CELL, pbc=True)
        samples.append(AtomicData.from_atoms(atoms, device=model.device, dtype=dtype))
    batch = Batch.from_data_list(samples)
    if cluster is not None:
        batch.pbc[cluster] = False
    compute_neighbors(batch, config=model.model_config.neighbor_config)
    return batch


def _compare(model: DeePMDModelWrapper, batch: Batch, reference: DeepPot) -> None:
    """Compare packed outputs with independent single-frame searches."""
    pred = model(batch)
    ptr = batch.batch_ptr[: batch.num_graphs + 1].tolist()
    for i, (lo, hi) in enumerate(pairwise(ptr)):
        kw = {}
        if getattr(batch, "charge", None) is not None:
            kw["charge_spin"] = [float(batch.charge[i]), float(batch.spin[i])]
        box = batch.cell[i].cpu().numpy() if batch.pbc[i].any() else None
        expected = reference.predict(
            batch.positions[lo:hi].cpu().numpy(),
            box,
            (batch.atomic_numbers[lo:hi] == 1).long().cpu().numpy(),
            **kw,
        )
        virial = expected["virial"].reshape(3, 3)
        stress = (
            -(virial + virial.T) / (2 * abs(np.linalg.det(box)))
            if box is not None
            else 0.0
        )
        np.testing.assert_allclose(
            pred["energy"][i].cpu(), expected["energy"].ravel(), atol=3e-5
        )
        np.testing.assert_allclose(
            pred["forces"][lo:hi].cpu(), expected["force"][0], atol=3e-5
        )
        np.testing.assert_allclose(pred["stress"][i].cpu(), stress, atol=1e-7)


def _strain_derivative(model: DeePMDModelWrapper, *, atol: float = 1e-9) -> None:
    batch = _batch(model, 5)
    x, h = batch.positions.clone(), batch.cell.clone()
    stress = model(batch)["stress"][0]
    torch.testing.assert_close(stress, stress.T)
    delta = 0.001
    values = []
    for sign in (-1, 1):
        # A shear deforms both positions and lattice at fixed fractional coordinates.
        batch.positions[:, 1] = x[:, 1] + sign * delta * x[:, 0]
        batch.cell[:, :, 1] = h[:, :, 1] + sign * delta * h[:, :, 0]
        values.append(model(batch)["energy"].item())
    derivative = (values[1] - values[0]) / (2 * delta)
    assert derivative == pytest.approx(
        stress[0, 1].item() * abs(np.linalg.det(_CELL)), rel=0.03, abs=atol
    )


def _derivatives(
    wrapper: DeePMDModelWrapper,
) -> tuple[Batch, dict[str, torch.Tensor]]:
    batch = _batch(wrapper, 3, 5, cluster=1)
    batch.cell.requires_grad_()
    with torch.inference_mode():
        outputs = wrapper(batch)
    assert not wrapper(batch)["stress"].requires_grad
    batch.cell.requires_grad_(False)
    return batch, outputs


def _check_device_round_trip(
    wrapper: DeePMDModelWrapper,
    expected: dict[str, torch.Tensor],
    source: Path | None = None,
) -> None:
    """Moving the loaded model must not reopen its input file."""
    if not _CUDA_NV:
        return
    if source is not None:
        source.unlink()
    for device in (_TEST_DEVICE, "cpu"):
        wrapper.to(device)
        moved = wrapper(_batch(wrapper, 3, 5, cluster=1))
        for key in expected:
            torch.testing.assert_close(
                moved[key].cpu(), expected[key], atol=3e-5, rtol=1e-5
            )


def test_live_models(tmp_path: Path) -> None:
    """Portable and exported weights preserve the live model's derivatives."""
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["pair_exclude_types"] = [[1, 1]]
    model = get_model(copy.deepcopy(config)).eval()
    data = serialize_model(model, config)
    data["min_nbor_dist"] = 0.695
    portable = tmp_path / "graph.dp"
    save_dp_model(str(portable), data)
    pte = tmp_path / "model.pte"
    export_model_record(str(pte), data, lower_kind="graph", with_comm=False)
    with torch.inference_mode():
        live = DeePMDModelWrapper(model, device="cpu", compute_stress=True)
    with live:
        batch, expected = _derivatives(live)
        _strain_derivative(live)
        with (
            live.narrowed_outputs({"energy"}),
            mock.patch.object(
                torch.autograd, "grad", wraps=torch.autograd.grad
            ) as grad,
        ):
            energy = live(batch)
            grad.assert_not_called()
        assert tuple(energy) == ("energy",)
        torch.testing.assert_close(energy["energy"], expected["energy"])
        with live.narrowed_outputs({"energy", "stress"}):
            torch.testing.assert_close(live(batch)["stress"], expected["stress"])
        _check_device_round_trip(live, expected)

    for source in (portable, pte):
        with torch.inference_mode():
            wrapper = DeePMDModelWrapper(source, device="cpu", compute_stress=True)
        with wrapper:
            _, actual = _derivatives(wrapper)
            evaluator = wrapper.adapter._model
            assert evaluator.get_model_def_script() == config
            assert (
                evaluator.feature_model("compute_embeddings").get_min_nbor_dist()
                == data["min_nbor_dist"]
            )
            torch.testing.assert_close(actual, expected)
            _check_device_round_trip(wrapper, actual, source)


def test_checkpoint_head(tmp_path: Path) -> None:
    """Compare the selected checkpoint head with direct evaluation of its weights."""
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["pair_exclude_types"] = [[1, 1]]
    path = _write_checkpoint(tmp_path / "model.pt", config, head="water")
    with torch.inference_mode():
        wrapper = DeePMDModelWrapper(
            path, head="water", device="cpu", compute_stress=True
        )
    with wrapper:
        batch, actual = _derivatives(wrapper)
        with DeepPot(str(path), head="water") as reference:
            _compare(wrapper, batch, reference)
        _check_device_round_trip(wrapper, actual, path)


@pytest.mark.parametrize(("empty", "cluster"), [(0, 0), (1, 0)])
def test_empty_partition_in_mixed_pbc_batch(empty: int, cluster: int) -> None:
    config = long_range_config()
    config["long_range"]["periodic"] = True
    config["type_map"] = ["O", "H"]
    with DeePMDModelWrapper(
        get_model(config), device="cpu", compute_stress=True
    ) as model:
        sizes = (0, 2) if empty == 0 else (2, 0)
        mixed = _batch(model, *sizes, cluster=cluster, dtype=torch.float32)
        result = model(mixed)
        single = _batch(
            model, 2, cluster=None if cluster == empty else 0, dtype=torch.float32
        )
        reference = model(single)
        for key in ("energy", "stress"):
            assert result[key].dtype == torch.float32
            assert torch.count_nonzero(result[key][empty]) == 0
            torch.testing.assert_close(result[key][1 - empty], reference[key][0])
        torch.testing.assert_close(result["forces"], reference["forces"])

        # The short-range descriptor does not require a fully periodic mesh.
        mixed.pbc[1 - empty] = mixed.pbc.new_tensor([True, False, False])
        with pytest.raises(ValueError, match="fully periodic"):
            model(mixed)
        model.compute_embeddings(mixed)
        model.compute_embeddings(single)
        torch.testing.assert_close(mixed.node_embeddings, single.node_embeddings)
        torch.testing.assert_close(
            mixed.graph_embeddings[1 - empty], single.graph_embeddings[0]
        )


def test_packed_outputs() -> None:
    """Predictions follow the active keys, while embeddings span storage capacity."""
    with DeePMDModelWrapper(
        get_model(copy.deepcopy(SMALL_DPA1_CONFIG)), device="cpu", compute_stress=True
    ) as model:
        batch = _batch(model, 3, 5, cluster=1, dtype=torch.float32)
        expected = model(batch)
        for key in ("forces", "stress"):
            with model.narrowed_outputs({key}):
                torch.testing.assert_close(model(batch), {key: expected[key]})
        with (
            model.narrowed_outputs({"magnetic_mask"}),
            pytest.warns(UserWarning, match="magnetic_mask"),
        ):
            assert not model(batch)

        empty = Batch.empty_like(batch, device=model.device)
        assert model(empty)["energy"].shape == (0, 1)
        model.compute_embeddings(empty)
        shapes = model.embedding_shapes
        assert empty.node_embeddings.shape[1:] == shapes["node_embeddings"]

        buffer = Batch.empty(
            num_systems=4,
            num_nodes=16,
            num_edges=1,
            template=batch,
            device=model.device,
        )
        model.compute_embeddings(buffer)
        model.compute_embeddings(batch)
        buffer.put(batch, torch.tensor([True, True]))
        # Recomputing must replace the transported values, not just retain them.
        buffer.node_embeddings.fill_(torch.nan)
        buffer.graph_embeddings.fill_(torch.nan)
        with torch.inference_mode():
            model.compute_embeddings(buffer)
        model.compute_embeddings(buffer)
        for name, size, capacity in (
            ("node_embeddings", 8, 16),
            ("graph_embeddings", 2, 4),
        ):
            assert batch[name].shape == (size, *shapes[name])
            assert empty[name].dtype == batch[name].dtype == torch.float64
            assert buffer[name].shape == (capacity, *shapes[name])
            torch.testing.assert_close(buffer[name][:size], batch[name])
        torch.testing.assert_close(
            batch.node_embeddings[3:].sum(0), batch.graph_embeddings[1]
        )


@_CUDA
def test_matrix_replay() -> None:
    """A captured matrix reads current values and returns independent device tensors."""

    class EdgeLoader:
        calls = 0

        def boxed_run(self, args: list[torch.Tensor]) -> list[torch.Tensor]:
            self.calls += 1
            # Unit energy per local atom exposes the counts read by each launch.
            return [args[2].double(), args[4]]

    device = env.DEVICE
    loader = EdgeLoader()
    outputs = ("energy", "force")
    runner = BoxedGraph(SimpleNamespace(loader=loader), device, outputs)
    session = GraphSession(
        runner, {"lower_input_kind": "graph"}, device, device_outputs=True
    )
    streams = [torch.cuda.Stream(device) for _ in range(2)]
    with torch.cuda.stream(streams[0]):
        nodes = torch.zeros(2, device=device, dtype=torch.long)
        x = torch.tensor([[0.0, 0, 0], [3.0, 0, 0]], device=device, dtype=torch.float64)
        shifts = nodes.new_tensor([[[-1, 0, 0]], [[1, 0, 0]]], dtype=torch.int32)
        batch = GraphBatch(
            positions=x,
            types=nodes,
            batch_idx=nodes,
            ptr=nodes.new_tensor([0, 2, 2]),
            matrix=nodes.new_tensor([[1], [0]], dtype=torch.int32),
            counts=nodes + 1,
            shifts=shifts.expand(-1, 2, -1).contiguous()[:, :1],
            cell=4 * torch.eye(3, device=device, dtype=x.dtype).repeat(2, 1, 1),
            pbc=None,
            charge_spin=None,
            fparam=None,
            aparam=None,
            active_outputs=outputs,
        )
        offsets = [
            nodes.new_tensor([0, 0, 2] if i % 2 else [0, 2, 2], dtype=torch.int32)
            for i in range(8)
        ]
    streams[1].wait_stream(streams[0])
    results = []
    request = GraphRequest.select(
        outputs,
        get_model(copy.deepcopy(SMALL_DPA1_CONFIG)).model_output_def(),
        "ener",
    )
    for i in range(8):
        with torch.cuda.stream(streams[i % 2]):
            if i == 4:
                # Change the borrowed address and contents at fixed extent.
                assert loader.calls == 2
                batch = replace(batch, matrix=torch.full_like(batch.matrix, -1))
            pbc = nodes.new_full((2, 3), i % 2, dtype=torch.uint8)
            # The producer can release each frame map before the consumer
            # stream finishes reading it.
            data = replace(
                batch,
                ptr=offsets.pop(0),
                batch_idx=nodes + i % 2,
                pbc=pbc,
                matrix=batch.matrix[:],
            )
            source = MatrixGraph(data, 5.0, None, session)
            del data
            result = session.run(
                source,
                lambda graph, types=source.types: graph_inputs(
                    GraphInputs(graph, types), (), eager=False
                ),
                x.dtype,
                False,
                request,
            )
            results.append(result)
    session.release()
    streams[1].synchronize()
    # The changed address runs directly until two consecutive layouts agree.
    assert loader.calls == 5
    for i, (result, delta) in enumerate(
        zip(results, (3, -1, 3, -1, 0, 0, 0, 0), strict=True)
    ):
        assert result["energy"].tolist() == ([0.0, 2.0] if i % 2 else [2.0, 0.0])
        assert result["force"][:, 0].tolist() == [delta, -delta]


def test_archive_lifetime(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Publication, private loading and cleanup are independent of object lifetime."""
    path = _write_checkpoint(tmp_path / "model.pt", _config("dpa1"))
    published = path.with_name("model-nvalchemi_single.pt2")
    logger = "deepmd.integrations.nvalchemi.adapter"
    caplog.set_level(logging.WARNING, logger=logger)
    with DeePMDModelWrapper.from_checkpoint(
        path, device=_TEST_DEVICE, freeze=True
    ) as wrapper:
        assert published.is_file()
        private = Path(wrapper.adapter._model.model_path)
        assert private.parent != tmp_path and private.name == published.name
        content = published.read_bytes()
        published.write_bytes(b"overwritten")
        assert private.read_bytes() == content
        published.write_bytes(content)
    assert not private.parent.exists()
    with DeePMDModelWrapper(published, device=_TEST_DEVICE, freeze=True):
        assert not any(record.name == logger for record in caplog.records)
    assert not tmp_path.joinpath("model-nvalchemi_single-nvalchemi_single.pt2").exists()


def _check_isolated_atom(wrapper: DeePMDModelWrapper, reference: DeepPot) -> None:
    # An isolated atom needs both guard slots even with no candidates.
    single = Batch.from_data_list(
        [
            AtomicData.from_atoms(
                Atoms("O", positions=_COORD[:1], cell=_CELL, pbc=True),
                device=wrapper.device,
                dtype=torch.float64,
            )
        ]
    )
    single.add_key(
        "neighbor_matrix",
        [torch.empty((1, 0), device=wrapper.device, dtype=torch.int32)],
        level="node",
    )
    single.add_key(
        "num_neighbors",
        [torch.zeros(1, device=wrapper.device, dtype=torch.int32)],
        level="node",
    )
    _compare(wrapper, single, reference)
    del single["cell"]
    with wrapper.narrowed_outputs({"energy"}), pytest.raises(ValueError, match="cell"):
        wrapper(single)


def test_compressed_descriptor_precision() -> None:
    """Packed and frame inputs preserve the compressed graph's edge precision."""
    config = _compressed_config(32)
    config["type_map"] = ["O", "H"]
    model = get_model(config).eval()
    model.enable_compression()
    with (
        DeepPot(model, device=_TEST_DEVICE) as reference,
        DeePMDModelWrapper(reference) as wrapper,
    ):
        batch = _batch(wrapper, 3)
        wrapper.compute_embeddings(batch)
        expected = reference.eval_descriptor(
            _COORD[:3], _CELL, np.array([0, 1, 0]), dtype="native"
        )
        actual = batch.node_embeddings.cpu().numpy()
        assert actual.dtype == expected.dtype == np.float32
        np.testing.assert_allclose(actual, expected[0], atol=3e-6)


def test_shared_cpu_metadata() -> None:
    """A NumPy write changes the occupied values without advancing the tensor version."""
    config = _compressed_config(32)
    config["type_map"] = ["O", "H"]
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    with (
        DeepPot(get_model(config), device="cpu") as dp,
        DeePMDModelWrapper(dp) as model,
    ):
        batch = _batch(model, 3)
        batch.charge = torch.zeros((1, 1))
        initial = model.adapt_input(batch)
        dp.get_model().atomic_model.descriptor.default_chg_spin[:] = [[2, 3]]
        np.testing.assert_array_equal(model.adapt_input(batch).charge_spin, [[0, 3]])
        np.testing.assert_array_equal(initial.charge_spin, [[0, 1]])
        batch.spin = torch.ones_like(batch.charge)
        original = model.adapt_input(batch)
        batch.atomic_numbers.numpy().flat[0] = 1
        batch.charge.numpy().flat[0] = 1
        batch.spin.numpy().flat[0] = 2
        changed = model.adapt_input(batch)
        assert original.types[0] == 0 and changed.types[0] == 1
        np.testing.assert_array_equal(original.charge_spin[0], [0.0, 1.0])
        np.testing.assert_array_equal(changed.charge_spin[0], [1.0, 2.0])

        invalid = _batch(model, 3)
        for dtype in (torch.bool, torch.complex64):
            invalid.charge = torch.ones((1, 1), dtype=dtype)
            with pytest.raises(ValueError, match="real integers"):
                model.adapt_input(invalid)
            assert model.adapt_input(batch).charge_spin is changed.charge_spin

        dp.get_model().atomic_model.descriptor.default_chg_spin = None
        with pytest.raises(ValueError, match="Both charge and spin"):
            model.compute_embeddings(_batch(model, 3))
        empty = Batch.empty_like(batch)
        model.compute_embeddings(empty)
        empty.put(batch, torch.tensor([True]))
        model.compute_embeddings(empty)
        model.compute_embeddings(batch)
        torch.testing.assert_close(empty.node_embeddings, batch.node_embeddings)


def _check_charge_changes(
    wrapper: DeePMDModelWrapper, source: Batch, reference: DeepPot, *, periodic: bool
) -> None:
    """Update conditions and atom types while retaining one replay session."""
    assert wrapper.adapter._model.charge_state_fold is not None
    source.charge = torch.zeros((3, 1), device=wrapper.device)
    source.spin = torch.ones_like(source.charge)
    source.charge[1] = 1
    source.spin[1] = 2
    b = Batch.empty_like(source)
    prefix = torch.tensor([True, True, False], device=wrapper.device)
    b.put(source, prefix)
    first = wrapper.adapt_input(b)
    second = wrapper.adapt_input(b)
    assert second.types is first.types
    assert second.charge_spin is first.charge_spin
    _compare(wrapper, b, reference)
    b.put(source, ~prefix)
    _compare(wrapper, b, reference)
    b.atomic_numbers[0] = 1
    b.charge.fill_(1)
    b.spin.fill_(2)
    _compare(wrapper, b, reference)
    b.charge[1] = 10000
    with pytest.raises(ValueError, match="charge"):
        wrapper(b)
    if periodic:
        b.charge.zero_()
        b.pbc[0, 0] = False
        with pytest.raises(ValueError, match="periodic"):
            wrapper(b)
    del b
    # An omitted state selects the model default after the charged batch dies.
    _compare(wrapper, _batch(wrapper, 3, 5, 4), reference)


@pytest.mark.parametrize("kind", ["dpa1", "dpa4c", "duo", "periodic"])
def test_packed_archive(
    tmp_path: Path, kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    if kind in ("duo", "periodic") and not _CUDA_NV:
        pytest.skip("compact CUDA graph")
    if kind == "dpa1":
        config = _config("dpa1")
    else:
        config = _compressed_config(32)
        config["type_map"] = ["O", "H"]
        config["descriptor"].update(
            n_blocks=2 if kind == "duo" else 1,
            add_chg_spin_ebd=True,
            default_chg_spin=[0.0, 1.0],
        )
        if kind == "periodic":
            config["long_range"] = long_range_config()["long_range"]
            config["long_range"].update(
                periodic=True, charge_net={"neuron": [16, 16], "seed": 23}
            )
    path = _write_checkpoint(tmp_path / "model.pt", config)
    logger = "deepmd.integrations.nvalchemi.adapter"
    caplog.set_level(logging.WARNING, logger=logger)
    with (
        DeePMDModelWrapper.from_checkpoint(
            path,
            device=_TEST_DEVICE,
            freeze=True,
            compute_stress=True,
            neighbor_skin=0.6,
        ) as wrapper,
        DeepPot(str(path)) as reference,
    ):
        assert not any(record.name == logger for record in caplog.records)
        if kind == "dpa1":
            _check_isolated_atom(wrapper, reference)
        b = _batch(wrapper, 3, 5, 4, cluster=1)
        _compare(wrapper, b, reference)
        result = wrapper(b)
        old = result["forces"].clone()
        for _ in range(3):
            b.positions[0, 0] += 0.01
            _compare(wrapper, b, reference)
        torch.testing.assert_close(result["forces"], old, atol=0, rtol=0)
        if kind == "periodic":
            # Vary the lattice within one mesh, then cross a mesh boundary.
            cells = _batch(wrapper, 3, 5)
            for scale in (1.0, 1.0, 1.0, 1.001, 1.5):
                cells.cell.copy_(cells.cell.new_tensor(_CELL) * scale)
                _compare(wrapper, cells, reference)
        with wrapper.narrowed_outputs({"energy"}):
            energy = wrapper(b)
        assert tuple(energy) == ("energy",)
        torch.testing.assert_close(
            wrapper(b)["energy"], energy["energy"], atol=3e-5, rtol=1e-5
        )
        if kind != "dpa1":
            _check_charge_changes(wrapper, b, reference, periodic=kind == "periodic")
        for sizes in [(5, 5, 5, 5), (2,)]:
            _compare(wrapper, _batch(wrapper, *sizes), reference)


def test_periodic_matrix_images(tmp_path: Path) -> None:
    """A boundary-crossing pair and a self-image both require lattice shifts."""
    path = _write_checkpoint(tmp_path / "model.pt", _config("dpa1"))
    with DeepPot(str(path), device=_TEST_DEVICE) as reference:
        with DeePMDModelWrapper(reference, compute_stress=True) as model:
            assert model.adapter._model is reference.session
            # Only the x axis admits images within the cutoff, so the full-cell
            # reference search also represents the partially periodic systems.
            for atoms in (
                Atoms("OH", positions=[[0, 0, 0], [7, 0, 0]], cell=[8, 12, 12]),
                Atoms("O", cell=[2.25, 12, 12]),
            ):
                atoms.pbc[0] = True
                data = AtomicData.from_atoms(
                    atoms, device=model.device, dtype=torch.float64
                )
                batch = Batch.from_data_list([data])
                compute_neighbors(batch, config=model.model_config.neighbor_config)
                _compare(model, batch, reference)

                del batch["neighbor_matrix_shifts"]
                batch.pbc.zero_()
                _compare(model, batch, reference)
                batch.pbc[0, 0] = True
                with pytest.raises(ValueError, match="neighbor_matrix_shifts"):
                    model(batch)
                del batch["pbc"]
                with pytest.raises(ValueError, match="neighbor_matrix_shifts"):
                    model(batch)

        # A borrowed predictor remains usable after the wrapper releases its buffers.
        assert np.isfinite(reference.predict(_COORD[:2], _CELL, [0, 1])["force"]).all()


def test_magnetic_batch() -> None:
    """Native moments remain differentiable inside an inference context."""
    # The two hosts can traverse the same neighbors in different orders.
    config = copy.deepcopy(_CONFIG)
    for block in ("descriptor", "fitting_net"):
        config[block]["precision"] = "float64"
    with (
        DeepPot(_model("spin", config), device="cpu") as potential,
        DeePMDModelWrapper(potential, atomic_number_to_type={8: 0, 1: 2}) as model,
    ):
        batch = _batch(model, 3)
        with model.narrowed_outputs(set()):
            assert not model(batch)
        with pytest.raises(ValueError, match="magnetic_moments"):
            model(batch)
        with torch.inference_mode():
            batch.add_key(
                "magnetic_moments", [torch.eye(3, dtype=torch.float64)], level="node"
            )
            result = model(batch)
            assert result["magnetic_mask"].tolist() == [True, False, True]
            assert torch.isfinite(result["magnetic_forces"]).all()
            vacant = Batch.empty_like(batch, device=model.device)
            empty = model(vacant)
            assert empty["magnetic_mask"].shape == (0,)
            assert empty["magnetic_forces"].shape == (0, 3)

        rows = model.adapt_input(vacant)
        domain = replace(
            rows,
            ptr=rows.ptr.new_zeros(2),
            domain=Domain(0, 3, lambda features: features),
            cell=None,
            pbc=None,
            shifts=None,
        )
        for _ in range(2):
            local = model.adapt_output(model.adapter.evaluate(domain), domain)
            assert local["energy"].shape == (1, 1)
            assert local["magnetic_mask"].shape == (0,)
            assert local["forces"].shape == local["magnetic_forces"].shape == (0, 3)
            torch.testing.assert_close(model(batch), result)

        atoms = Atoms(
            "OHO", positions=_COORD[:3], cell=_CELL, pbc=True, magmoms=np.eye(3)
        )
        atoms.calc = DP(potential, type_dict={"O": 0, "H": 2})
        np.testing.assert_array_equal(
            atoms.calc.get_property("magnetic_mask", atoms), result["magnetic_mask"]
        )
        np.testing.assert_allclose(
            atoms.calc.get_property("magnetic_forces", atoms),
            result["magnetic_forces"],
            atol=1e-8,
        )


def test_parameters_and_species(tmp_path: Path) -> None:
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    path = _write_checkpoint(tmp_path / "model.pt", config)
    with (
        DeePMDModelWrapper(path, device=_TEST_DEVICE) as model,
        DeepPot(str(path)) as reference,
    ):
        batch = _batch(model, 4)
        with pytest.raises(ValueError, match="fparam"):
            model(batch)
        model.compute_embeddings(batch)
        descriptor = reference.eval_descriptor(_COORD[:4], _CELL, [0, 1, 0, 1])
        np.testing.assert_allclose(
            batch.node_embeddings.cpu(), descriptor[0], atol=1e-8
        )
        with pytest.raises(ValueError, match="type index"):
            DeePMDModelWrapper(reference, atomic_number_to_type={8: 0, 1: 0.5})
    with DeePMDModelWrapper(
        path,
        device=_TEST_DEVICE,
        default_fparam=[1.0, 2.0],
        default_aparam=[0.1],
        fparam_key="state",
        aparam_key="site",
    ) as model:
        pair = _batch(model, 1, 1)
        pair.state = pair.positions.new_tensor([[1.0], [2.0]])
        with pytest.raises(ValueError, match="state"):
            model.adapt_input(pair)
        # Node rows with the correct channel width are not system rows.
        pair = _batch(model, 1, 2)
        pair.add_key(
            "state",
            [pair.positions.new_zeros((n, 2)) for n in (1, 2)],
            level="node",
        )
        with pytest.raises(ValueError, match="state"):
            model.adapt_input(pair)
        b = _batch(model, 4)
        e = model(b)["energy"]
        b.state = b.positions.new_tensor([[3.0, 4.0]])
        b.add_key("site", [b.positions.new_full((4, 1), 0.3)], level="node")
        result = model(b)
        assert not torch.equal(e, result["energy"])
        with DeepPot(str(path)) as reference:
            ref = reference.predict(
                _COORD[:4], _CELL, [0, 1, 0, 1], fparam=[3.0, 4.0], aparam=[0.3] * 4
            )
        np.testing.assert_allclose(result["forces"].cpu(), ref["force"][0], atol=1e-8)
        b.atomic_numbers[0] = 119
        with pytest.raises(ValueError, match=r"Atomic numbers must be in .*\[1, 118\]"):
            model(b)
        b.atomic_numbers[0] = 2
        with pytest.raises(ValueError, match="atomic_number_to_type"):
            model(b)


def test_unsupported_model_sources(tmp_path: Path) -> None:
    for kind in ("se_e2_a", "dpa3"):
        with pytest.raises(NotImplementedError, match="ASE"):
            DeePMDModelWrapper(
                _write_checkpoint(tmp_path / f"{kind}.pt", _config(kind))
            )
    invalid = tmp_path / "model.unknown"
    invalid.touch()
    with pytest.raises(ValueError, match=r"model\.unknown"):
        DeePMDModelWrapper(invalid)
    with pytest.raises(TypeError, match="Identity"):
        DeePMDModelWrapper(torch.nn.Identity())
    live = get_model(copy.deepcopy(SMALL_DPA1_CONFIG))
    portable = tmp_path / "bounded.dp"
    save_dp_model(
        str(portable),
        {
            "model": live.serialize(),
            "lower_input_kind": "graph",
            "bounded_neighbors": True,
        },
    )
    with pytest.raises(NotImplementedError, match="full neighborhood"):
        DeePMDModelWrapper(portable, freeze=True)


def test_stress_and_periodic_cell() -> None:
    live = get_model(copy.deepcopy(SMALL_DPA1_CONFIG))
    with DeePMDModelWrapper(live, device=_TEST_DEVICE, compute_stress=True) as model:
        b = _batch(model, 3, 4, cluster=1)
        b.cell[1].zero_()
        s = model(b)["stress"]
        assert torch.isfinite(s[0]).all() and not s[1].any()
        b.pbc[0, 2] = False
        assert torch.isfinite(model(b)["stress"]).all()
        b.cell[0, 2].zero_()
        with pytest.raises(ValueError, match="finite, nonzero cell volume"):
            model(b)
        with model.narrowed_outputs({"energy", "forces"}):
            assert all(torch.isfinite(value).all() for value in model(b).values())
        b = Batch.from_data_list(
            [
                AtomicData.from_atoms(
                    Atoms("OHH", positions=_COORD[:3]), device=model.device
                )
            ]
        )
        compute_neighbors(b, config=model.model_config.neighbor_config)
        with pytest.raises(ValueError, match="cell"):
            model(b)
        # Embeddings do not require the cell needed to normalize stress.
        assert model.compute_embeddings(b).node_embeddings.shape[0] == 3
        model.model_config.active_outputs.remove("stress")
        assert "stress" not in model(b)
        b.add_key(
            "pbc",
            [torch.ones((1, 3), dtype=torch.bool, device=model.device)],
            level="system",
        )
        with pytest.raises(ValueError, match="cell"):
            model(b)


@_CUDA
def test_dynamics() -> None:
    with DeePMDModelWrapper(
        get_model(copy.deepcopy(SMALL_DPA1_CONFIG)),
        device=_TEST_DEVICE,
        compute_stress=True,
    ) as model:
        b = _batch(model, 4, 5, 3, dtype=torch.float32)
        t = torch.linspace(200.0, 400.0, 3, device=b.device)

        LBFGSVariableCell(model, hooks=model.make_neighbor_hooks()).run(b, n_steps=2)
        stages = FusedStage(
            [
                (
                    0,
                    FIRE2(
                        model,
                        dt=0.2,
                        n_steps=1,
                        convergence_hook=ConvergenceHook.from_fmax(0.05),
                    ),
                ),
                (
                    1,
                    NVTLangevin(model, dt=0.5, temperature=t, friction=0.01, n_steps=1),
                ),
                (
                    2,
                    NPT(
                        model,
                        dt=0.5,
                        temperature=t,
                        pressure=0.0,
                        barostat_time=1000.0,
                        thermostat_time=100.0,
                        n_steps=2,
                    ),
                ),
            ],
            hooks=model.make_neighbor_hooks(),
        )
        stages.run(b, n_steps=4)
        assert torch.isfinite(b.positions).all()
        assert (b.status == stages.exit_status).all()


@_CUDA
def test_dispersion(tmp_path: Path) -> None:
    # Hydrogen and oxygen require table indices through eight.
    params = tmp_path / "d3.pt"
    torch.save(
        {
            "rcov": torch.full((9,), 1.5),
            "r4r2": torch.full((9,), 2.0),
            "c6ab": torch.full((9, 9, 5, 5), 4.0),
            "cn_ref": torch.zeros((9, 9, 5, 5)),
        },
        params,
    )
    with DeePMDModelWrapper(
        get_model(copy.deepcopy(SMALL_DPA1_CONFIG)),
        device=_TEST_DEVICE,
        compute_stress=True,
    ) as model:
        d3 = DFTD3ModelWrapper(
            a1=0.4289,
            a2=4.4407,
            s8=0.7875,
            cutoff=8.0,
            param_file=params,
            auto_download=False,
        ).to(model.device)
        d3.model_config.active_outputs.add("stress")
        pair = model + d3
        b = _batch(model, 5, dtype=torch.float32)
        a = model(b)
        compute_neighbors(b, config=d3.model_config.neighbor_config)
        d = d3(b)
        # A composite potential can require distinct lists at different cutoffs.
        ctx = HookContext(batch=b, model=pair)
        for hook in pair.make_neighbor_hooks():
            hook(ctx, hook.stage)
        result = pair(b)
        assert set(result) == {"energy", "forces", "stress"}
        for key in ("energy", "forces", "stress"):
            torch.testing.assert_close(result[key], a[key] + d[key])


def test_checkpoint_eager_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "model.pt", _config("dpa1"))
    logger = "deepmd.integrations.nvalchemi.adapter"
    with (
        caplog.at_level(logging.WARNING, logger=logger),
        mock.patch.object(torch, "load", wraps=torch.load) as load,
        DeePMDModelWrapper(checkpoint, device="cpu", freeze=False),
    ):
        load.assert_called_once()
        assert not tmp_path.joinpath("model-nvalchemi_single.pt2").exists()
    (warning,) = [r.getMessage() for r in caplog.records if r.name == logger]
    assert "freeze=True" in warning
