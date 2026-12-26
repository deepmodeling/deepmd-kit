# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed graph inference and dynamics with the NVIDIA ALCHEMI Toolkit."""

from __future__ import (
    annotations,
)

import copy
import gc
import json
import logging
import zipfile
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
    DynamicsStage,
    FusedStage,
    LBFGSVariableCell,
    NVTLangevin,
)
from nvalchemi.hooks import (
    NeighborListHook,
)
from nvalchemi.models.dftd3 import (
    DFTD3ModelWrapper,
)
from nvalchemi.neighbors import (
    compute_neighbors,
)

from deepmd.dpmodel.utils.serialization import (
    save_dp_model,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.nvalchemi import (
    DeePMDModelWrapper,
)
from deepmd.nvalchemi.adapter import (
    GraphBatch,
)
from deepmd.pt.utils.nv_nlist import (
    is_nv_available,
)
from deepmd.pt_expt.infer.graph_session import (
    GraphSession,
)
from deepmd.pt_expt.infer.loader import (
    BoxedGraph,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.utils import (
    env,
)
from deepmd.pt_expt.utils.matrix_graph import (
    MatrixGraph,
)
from deepmd.pt_expt.utils.serialization import (
    deserialize_to_file,
)

from .infer.test_graph_deepeval import (
    DPA1_CONFIG,
)
from .model.test_dpa4_canonical import (
    _model,
)
from .model.test_dpa4c_graph_lower import (
    _compressed_config,
)
from .model.test_long_range import _config as long_range_config
from .test_calculator import (
    _write_checkpoint,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops.deepmd, "nv_matrix_to_canonical_into"),
    reason="requires the PT operator library",
)
_CUDA_NV = env.DEVICE.type == "cuda" and is_nv_available("cuda")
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
        energy, force, virial = reference.eval(
            batch.positions[lo:hi].cpu().numpy(),
            box,
            (batch.atomic_numbers[lo:hi] == 1).long().cpu().numpy(),
            **kw,
        )
        stress = (
            -(virial.reshape(3, 3) + virial.reshape(3, 3).T)
            / (2 * abs(np.linalg.det(box)))
            if box is not None
            else 0.0
        )
        np.testing.assert_allclose(pred["energy"][i].cpu(), energy.ravel(), atol=3e-5)
        np.testing.assert_allclose(pred["forces"][lo:hi].cpu(), force[0], atol=3e-5)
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


def test_live_models(tmp_path: Path) -> None:
    """A checkpoint, portable weights and a live module give the same derivatives."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["pair_exclude_types"] = [[1, 1]]
    model = get_model(copy.deepcopy(config)).eval()
    data = {"model": model.serialize(), "model_def_script": config}
    portable = tmp_path / "graph.dp"
    save_dp_model(str(portable), copy.deepcopy(data))
    path = _write_checkpoint(tmp_path / "model.pt", "dpa1", config=config)
    pte = tmp_path / "model.pte"
    deserialize_to_file(str(pte), data, lower_kind="graph", with_comm=False)
    legacy = tmp_path / "edge.pte"
    with zipfile.ZipFile(pte) as src, zipfile.ZipFile(legacy, "w") as dst:
        for name in src.namelist():
            blob = src.read(name)
            if name.endswith("/extra/metadata.json"):
                blob = json.dumps(
                    {**json.loads(blob), "lower_input_kind": "edge_vec"}
                ).encode()
            dst.writestr(name, blob)
    with pytest.raises(NotImplementedError, match="edge_vec"):
        DeePMDModelWrapper(legacy)
    for source in (model, portable, pte, path):
        with torch.inference_mode():
            wrapper = DeePMDModelWrapper(source, device="cpu", compute_stress=True)
        with wrapper:
            batch = _batch(wrapper, 3, 5, cluster=1)
            batch.cell.requires_grad_()
            with torch.inference_mode():
                out = wrapper(batch)
            assert not wrapper(batch)["stress"].requires_grad
            batch.cell.requires_grad_(False)
            if source is model:
                expected = out
                _strain_derivative(wrapper)
                empty = Batch.empty_like(batch, device=wrapper.device)
                assert wrapper(empty)["energy"].shape == (0, 1)
                wrapper.compute_embeddings(empty)
                assert (
                    empty.node_embeddings.shape[1:]
                    == wrapper.embedding_shapes["node_embeddings"]
                )
                wrapper.compute_embeddings(batch)
                assert batch.node_embeddings.shape == (
                    8,
                    *wrapper.embedding_shapes["node_embeddings"],
                )
                torch.testing.assert_close(
                    batch.node_embeddings[3:].sum(0), batch.graph_embeddings[1]
                )
            elif source == path:
                _compare(wrapper, batch, DeepPot(str(path)))
            else:
                for key in out:
                    torch.testing.assert_close(out[key], expected[key])


@_CUDA
def test_matrix_replay() -> None:
    """A captured matrix reads current values and returns independent device tensors."""
    from torch.utils import (
        _pytree,
    )

    class EdgeLoader:
        calls = 0

        def get_call_spec(self) -> tuple[str, str]:
            spec = _pytree.tree_structure({"vectors": 0})
            return "", _pytree.treespec_dumps(spec)

        def boxed_run(self, args: list[torch.Tensor]) -> list[torch.Tensor]:
            self.calls += 1
            return [args[4]]

    device = env.DEVICE
    loader = EdgeLoader()
    runner = BoxedGraph(SimpleNamespace(loader=loader), device)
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
            ptr=nodes.new_tensor([0, 2]),
            matrix=nodes.new_tensor([[1], [0]], dtype=torch.int32),
            counts=nodes + 1,
            shifts=shifts.expand(-1, 2, -1).contiguous()[:, :1],
            cell=4 * torch.eye(3, device=device, dtype=x.dtype)[None],
            pbc=None,
            charge_spin=None,
            fparam=None,
            aparam=None,
        )
    streams[1].wait_stream(streams[0])
    results = []
    for i in range(4):
        with torch.cuda.stream(streams[i % 2]):
            pbc = nodes.new_full((1, 3), i % 2, dtype=torch.uint8)
            data = replace(batch, pbc=pbc, matrix=batch.matrix[:])
            source = MatrixGraph(data, 5.0, None, session)
            result = session.run(source, (), x.dtype, False, False, ("vectors",))
            results.append(result["vectors"])
    session.release()
    streams[1].synchronize()
    assert loader.calls == 2  # Eager warmup and capture; two device replays.
    for result, delta in zip(results, (3, -1, 3, -1), strict=True):
        assert result[:, 0].tolist() == [delta, -delta]


@pytest.mark.parametrize("kind", ["dpa1", "dpa2", "dpa4c", "duo", "periodic"])
def test_packed_archive(tmp_path: Path, kind: str) -> None:
    config = None
    if kind in ("duo", "periodic") and not _CUDA_NV:
        pytest.skip("compact CUDA graph")
    if kind in ("dpa4c", "duo", "periodic"):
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
    path = _write_checkpoint(tmp_path / "model.pt", kind, config=config)
    with DeePMDModelWrapper.from_checkpoint(
        path,
        device=_TEST_DEVICE,
        freeze=True,
        compute_stress=True,
        neighbor_skin=0.6,
    ) as wrapper:
        if path.suffix == ".pt":
            assert path.with_name(f"{path.stem}-nvalchemi_single.pt2").is_file()
        reference = DeepPot(str(path))
        if kind == "dpa1":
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
        b = _batch(wrapper, 3, 5, 4, cluster=1)
        _compare(wrapper, b, reference)
        result = wrapper(b)
        old = result["forces"].clone()
        for _ in range(3):
            b.positions[0, 0] += 0.01
            _compare(wrapper, b, reference)
        torch.testing.assert_close(result["forces"], old, atol=0, rtol=0)
        if config is not None:
            assert wrapper.adapter._model._charge_state_fold is not None
            b.charge = torch.zeros((3, 1), device=wrapper.device)
            b.spin = torch.ones_like(b.charge)
            b.charge[1] = 1
            b.spin[1] = 2
            source = b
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
            if kind == "periodic":
                b.charge.zero_()
                b.pbc[0, 0] = False
                with pytest.raises(ValueError, match="periodic"):
                    wrapper(b)
            del b
            # An omitted state selects the model default after the charged batch dies.
            _compare(wrapper, _batch(wrapper, 3, 5, 4), reference)
        for sizes in [(5, 5, 5, 5), (2,)]:
            batch = _batch(wrapper, *sizes)
            _compare(wrapper, batch, reference)
            session = wrapper.adapter._model._session
            if session is not None:
                assert session._capacity == max(2, batch.neighbor_matrix.numel())


def test_periodic_matrix_images(tmp_path: Path) -> None:
    """A boundary-crossing pair and a self-image both require lattice shifts."""
    path = _write_checkpoint(tmp_path / "model.pt", "dpa1")
    reference = DeepPot(str(path))
    with DeePMDModelWrapper(path, device=_TEST_DEVICE, compute_stress=True) as model:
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


def test_magnetic_batch() -> None:
    """Native moments remain differentiable inside an inference context."""
    with DeePMDModelWrapper(
        _model("spin"), device="cpu", atomic_number_to_type={8: 0, 1: 2}
    ) as model:
        batch = _batch(model, 3)
        with pytest.raises(ValueError, match="magnetic_moments"):
            model(batch)
        with torch.inference_mode():
            batch.add_key(
                "magnetic_moments", [torch.eye(3, dtype=torch.float64)], level="node"
            )
            result = model(batch)
            assert result["magnetic_mask"].tolist() == [True, False, True]
            assert torch.isfinite(result["magnetic_forces"]).all()
            empty = model(Batch.empty_like(batch, device=model.device))
            assert empty["magnetic_mask"].shape == (0,)
            assert empty["magnetic_forces"].shape == (0, 3)


def test_parameters_and_species(tmp_path: Path) -> None:
    config = copy.deepcopy(DPA1_CONFIG)
    config["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    path = _write_checkpoint(tmp_path / "model.pt", "dpa1", config=config)
    with DeePMDModelWrapper(
        path,
        device=_TEST_DEVICE,
        default_fparam=[1.0, 2.0],
        default_aparam=[0.1],
        fparam_key="state",
        aparam_key="site",
    ) as model:
        b = _batch(model, 4)
        e = model(b)["energy"]
        b.state = b.positions.new_tensor([[3.0, 4.0]])
        b.add_key("site", [b.positions.new_full((4, 1), 0.3)], level="node")
        result = model(b)
        assert not torch.equal(e, result["energy"])
        ref = DeepPot(str(path)).eval(
            _COORD[:4], _CELL, [0, 1, 0, 1], fparam=[3.0, 4.0], aparam=[0.3] * 4
        )
        np.testing.assert_allclose(result["forces"].cpu(), ref[1][0], atol=1e-8)
        b.atomic_numbers[0] = 119
        with pytest.raises(ValueError, match="Unknown atomic"):
            model(b)


def test_stress_and_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import deepmd.nvalchemi as nv

    with monkeypatch.context() as patch:
        patch.setattr(nv, "version", lambda name: "0.3.0")
        with pytest.raises(ImportError, match="nvalchemi-toolkit-ops"):
            nv._check_dependencies()
    for kind in ("dense", "dpa3", "pt"):
        with pytest.raises(NotImplementedError, match="ASE"):
            DeePMDModelWrapper(_write_checkpoint(tmp_path / f"{kind}.pt", kind))
    with pytest.raises(NotImplementedError, match="convert-backend"):
        DeePMDModelWrapper("model.pb")
    with DeePMDModelWrapper(
        get_model(copy.deepcopy(DPA1_CONFIG)),
        device=_TEST_DEVICE,
        compute_stress=True,
    ) as model:
        b = _batch(model, 3, 4, cluster=1)
        b.cell.zero_()
        s = model(b)["stress"]
        assert not torch.isfinite(s[0]).all() and not s[1].any()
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
        get_model(copy.deepcopy(DPA1_CONFIG)),
        device=_TEST_DEVICE,
        compute_stress=True,
    ) as model:
        b = _batch(model, 4, 5, 3, dtype=torch.float32)
        t = torch.linspace(200.0, 400.0, 3, device=b.device)

        def neighbors() -> list[NeighborListHook]:
            return [
                NeighborListHook(
                    model.model_config.neighbor_config,
                    stage=DynamicsStage.BEFORE_COMPUTE,
                )
            ]

        LBFGSVariableCell(model, hooks=neighbors()).run(b, n_steps=2)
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
            hooks=neighbors(),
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
        get_model(copy.deepcopy(DPA1_CONFIG)),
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
        compute_neighbors(b, config=pair.model_config.neighbor_config)
        result = pair(b)
        a, d = model(b), d3(b)
        for key in result:
            torch.testing.assert_close(result[key], a[key] + d[key])


def test_checkpoint_freeze_policy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Direct .pt checkpoints warn on freeze=False and publish owned .pt2 on freeze=True."""
    checkpoint = _write_checkpoint(tmp_path / "model.pt", "dpa1")
    published = tmp_path / "model-nvalchemi_single.pt2"

    with caplog.at_level(
        logging.WARNING, logger="deepmd.pt_expt.infer.nvalchemi_adapter"
    ):
        with DeePMDModelWrapper(checkpoint, device="cpu", freeze=False):
            pass
    assert any("freeze=True" in rec.message for rec in caplog.records)
    assert not published.exists()

    caplog.clear()
    with caplog.at_level(
        logging.WARNING, logger="deepmd.pt_expt.infer.nvalchemi_adapter"
    ):
        wrapper = DeePMDModelWrapper(checkpoint, device="cpu", freeze=True)
    assert not caplog.records
    assert published.is_file()

    private = Path(wrapper.adapter._model.model_path)
    assert private.name == published.name
    assert private.parent != tmp_path
    assert private.is_file()
    published_bytes = published.read_bytes()
    published.write_bytes(b"overwritten")
    assert private.read_bytes() == published_bytes
    published.write_bytes(published_bytes)

    wrapper.close()
    del wrapper
    gc.collect()
    assert not private.parent.exists()

    with caplog.at_level(
        logging.WARNING, logger="deepmd.pt_expt.infer.nvalchemi_adapter"
    ):
        with DeePMDModelWrapper(published, device="cpu", freeze=True):
            pass
    assert not caplog.records
    assert not tmp_path.joinpath("model-nvalchemi_single-nvalchemi_single.pt2").exists()
