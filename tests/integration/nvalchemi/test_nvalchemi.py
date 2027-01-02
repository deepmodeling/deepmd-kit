# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed graph inference and dynamics with the NVIDIA ALCHEMI Toolkit."""

from __future__ import (
    annotations,
)

import copy
from itertools import (
    pairwise,
)
from typing import (
    TYPE_CHECKING,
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

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.integrations.ase import (
    DP,
)
from deepmd.integrations.nvalchemi import (
    DeePMDModelWrapper,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.long_range import _config as long_range_config
from tests.cases.compositions.long_range import (
    _mesh_boundary_model,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    THREE_BLOCK_CONFIG,
    three_block_model,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.cases.model_inputs.water import (
    _config,
)
from tests.support.checkpoint.writing import (
    _write_checkpoint,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

_TEST_DEVICE = default_device()
_CUDA = pytest.mark.skipif(
    _TEST_DEVICE.type != "cuda", reason="CUDA required for dynamics"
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


def _compare(model: DeePMDModelWrapper, batch: Batch, reference: infer.Session) -> None:
    """Compare packed outputs with independent single-frame searches."""
    pred = model(batch)
    ptr = batch.batch_ptr[: batch.num_graphs + 1].tolist()
    for i, (lo, hi) in enumerate(pairwise(ptr)):
        conditions = {}
        if getattr(batch, "charge", None) is not None:
            conditions["charge_spin"] = [float(batch.charge[i]), float(batch.spin[i])]
        box = batch.cell[i].cpu().numpy() if batch.pbc[i].any() else None
        expected = reference.predict(
            AtomicFrames(
                batch.positions[lo:hi].cpu().numpy(),
                (batch.atomic_numbers[lo:hi] == 1).long().cpu().numpy(),
                pbc=box is not None,
                cell=box,
                conditions=conditions,
            ),
            outputs=("energy", "force", "virial"),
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


@pytest.mark.native_ci
def test_matrix_preserves_mesh_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two frames with identical FP32 geometry use different reciprocal meshes."""
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    with DeePMDModelWrapper(_mesh_boundary_model(), device="cpu") as model:
        samples = []
        for length in (9.0, 9.0 + 2**-25):
            atoms = Atoms(
                "OH", positions=[[1, 1, 1], [3, 1, 1]], cell=[length, 8, 8], pbc=True
            )
            samples.append(
                AtomicData.from_atoms(atoms, device=model.device, dtype=torch.float64)
            )
        batch = Batch.from_data_list(samples)
        compute_neighbors(batch, config=model.model_config.neighbor_config)
        energy = model(batch)["energy"]
        assert abs(energy[1] - energy[0]).item() > 1e-6


@pytest.mark.native_ci
def test_ragged_groups() -> None:
    with (
        infer.open_session(build(_config("dpa1")), device=_TEST_DEVICE) as session,
        DeePMDModelWrapper(session, compute_stress=True) as model,
    ):
        for sizes in ((3, 5), (4, 4), (2, 3, 3)):
            batch = _batch(model, *sizes)
            _compare(model, batch, session)
            batch.pbc[1] = False
            _compare(model, batch, session)
        batch.batch_idx[0] = 1
        with pytest.raises(ValueError, match="batch_idx"):
            model(batch)
        batch.batch_idx[0] = 0
        batch.neighbor_matrix[0, 0] = 2
        with pytest.raises(ValueError, match="same frame"):
            model(batch)


@pytest.mark.native_ci
@pytest.mark.parametrize(("empty", "cluster"), [(0, 0), (1, 0)])
def test_empty_partition_in_mixed_pbc_batch(empty: int, cluster: int) -> None:
    config = long_range_config()
    config["long_range"]["periodic"] = True
    config["type_map"] = ["O", "H"]
    with DeePMDModelWrapper(build(config), device="cpu", compute_stress=True) as model:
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


@pytest.mark.native_ci
def test_packed_outputs() -> None:
    """Predictions follow the active keys, while embeddings span storage capacity."""
    with DeePMDModelWrapper(
        build(copy.deepcopy(SMALL_DPA1_CONFIG)), device="cpu", compute_stress=True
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


@pytest.mark.native_ci
def test_shared_cpu_metadata() -> None:
    """A NumPy write changes the occupied values without advancing the tensor version."""
    config = _compressed_config(32)
    config["type_map"] = ["O", "H"]
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    live = build(config).to("cpu").eval()
    with (
        infer.open_session(live, device="cpu") as dp,
        DeePMDModelWrapper(dp) as model,
    ):
        batch = _batch(model, 3)
        batch.charge = torch.zeros((1, 1))
        initial = model.batch_views(batch)
        live.atomic_model.descriptor.default_chg_spin[:] = [2, 3]
        np.testing.assert_array_equal(model.batch_views(batch).charge_spin, [[0, 3]])
        np.testing.assert_array_equal(initial.charge_spin, [[0, 1]])
        batch.spin = torch.ones_like(batch.charge)
        original = model.batch_views(batch)
        batch.atomic_numbers.numpy().flat[0] = 1
        batch.charge.numpy().flat[0] = 1
        batch.spin.numpy().flat[0] = 2
        changed = model.batch_views(batch)
        assert original.types[0] == 0 and changed.types[0] == 1
        np.testing.assert_array_equal(original.charge_spin[0], [0.0, 1.0])
        np.testing.assert_array_equal(changed.charge_spin[0], [1.0, 2.0])

        invalid = _batch(model, 3)
        for dtype in (torch.bool, torch.complex64):
            invalid.charge = torch.ones((1, 1), dtype=dtype)
            with pytest.raises(ValueError, match="real integers"):
                model.batch_views(invalid)
            torch.testing.assert_close(
                model.batch_views(batch).charge_spin, changed.charge_spin
            )

    # A borrowed session observes in-place edits. Replacing the default
    # changes the model definition and requires a fresh binding.
    live.atomic_model.descriptor.default_chg_spin = None
    with DeePMDModelWrapper(live, device="cpu") as model:
        with pytest.raises(ValueError, match="Both charge and spin"):
            model.compute_embeddings(_batch(model, 3))
        empty = Batch.empty_like(batch)
        model.compute_embeddings(empty)
        empty.put(batch, torch.tensor([True]))
        model.compute_embeddings(empty)
        model.compute_embeddings(batch)
        torch.testing.assert_close(empty.node_embeddings, batch.node_embeddings)


@pytest.mark.native_ci
def test_magnetic_batch() -> None:
    """Native moments remain differentiable inside an inference context."""
    # The two hosts can traverse the same neighbors in different orders.
    config = copy.deepcopy(THREE_BLOCK_CONFIG)
    for block in ("descriptor", "fitting_net"):
        config[block]["precision"] = "float64"
    with (
        infer.open_session(
            three_block_model("spin", config, device=default_device()), device="cpu"
        ) as potential,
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


@pytest.mark.native_ci
def test_parameters_and_species(tmp_path: Path) -> None:
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["fitting_net"].update(numb_fparam=2, numb_aparam=1)
    path = _write_checkpoint(tmp_path / "model.pt", config)
    with (
        DeePMDModelWrapper(path, device=_TEST_DEVICE) as model,
        infer.open_session(str(path)) as reference,
    ):
        batch = _batch(model, 4)
        with pytest.raises(ValueError, match="fparam"):
            model(batch)
        model.compute_embeddings(batch)
        descriptor = reference.predict(
            AtomicFrames(_COORD[:4], [0, 1, 0, 1], cell=_CELL, pbc=True),
            features=("descriptor",),
        )["descriptor"]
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
            model.batch_views(pair)
        # Node rows with the correct channel width are not system rows.
        pair = _batch(model, 1, 1)
        pair.add_key(
            "state",
            [pair.positions.new_zeros((n, 2)) for n in (1, 1)],
            level="node",
        )
        with pytest.raises(ValueError, match="state"):
            model.batch_views(pair)
        b = _batch(model, 4)
        e = model(b)["energy"]
        b.state = b.positions.new_tensor([[3.0, 4.0]])
        b.add_key("site", [b.positions.new_full((4, 1), 0.3)], level="node")
        result = model(b)
        assert not torch.equal(e, result["energy"])
        with infer.open_session(str(path)) as reference:
            ref = reference.predict(
                AtomicFrames(
                    _COORD[:4],
                    [0, 1, 0, 1],
                    cell=_CELL,
                    pbc=True,
                    conditions={"fparam": [3.0, 4.0], "aparam": [0.3]},
                ),
                outputs=("force",),
            )
        np.testing.assert_allclose(result["forces"].cpu(), ref["force"][0], atol=1e-8)
        b.atomic_numbers[0] = 119
        with pytest.raises(ValueError, match="atomic_number_to_type"):
            model(b)
        b.atomic_numbers[0] = 2
        with pytest.raises(ValueError, match="atomic_number_to_type"):
            model(b)


@pytest.mark.native_ci
def test_stress_and_periodic_cell() -> None:
    live = build(copy.deepcopy(SMALL_DPA1_CONFIG))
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


@pytest.mark.cuda_ci
@_CUDA
def test_dynamics() -> None:
    with DeePMDModelWrapper(
        build(copy.deepcopy(SMALL_DPA1_CONFIG)),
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


@pytest.mark.cuda_ci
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
        build(copy.deepcopy(SMALL_DPA1_CONFIG)),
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


@pytest.mark.native_cpu_ci
def test_freeze_and_reopen(tmp_path: Path) -> None:
    """The actual published candidate program remains independent of the source."""
    config = _config("dpa1")
    config["descriptor"].update(tebd_input_mode="strip", sel=4, precision="float64")
    module = build(config).eval()
    module.min_nbor_dist = 0.5
    path = tmp_path / "potential.pt2"
    with (
        infer.open_session(module, device="cpu") as reference,
        DeePMDModelWrapper(
            module, device="cpu", freeze=True, destination=path, compute_stress=True
        ) as model,
        DeePMDModelWrapper(path, device="cpu", compute_stress=True) as reopened,
    ):
        assert model.session.deployed
        assert model.artifact.info.compression is not None
        assert not reopened.session.feature_specs
        for calculator in (model, reopened):
            batch = _batch(calculator, 3, 4)
            saved = calculator(batch)
            initial = saved["forces"].clone()
            batch.positions[0, 1] += 0.05
            _compare(calculator, batch, reference)
            torch.testing.assert_close(saved["forces"], initial)
            batch.pbc[1] = False
            _compare(calculator, batch, reference)


@pytest.mark.native_ci
def test_bounded_potential() -> None:
    with pytest.raises(NotImplementedError, match="full neighborhoods"):
        DeePMDModelWrapper(build(_config("se_e2_a")), device="cpu")


@pytest.mark.native_ci
@pytest.mark.parametrize("cluster", [None, 0])
def test_empty_frame_charge_state(cluster: int | None) -> None:
    """An empty system still carries the electronic state of its frame."""
    config = _compressed_config(32)
    config["type_map"] = ["O", "H"]
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    live = build(config).to(_TEST_DEVICE).eval()
    live.fixed_charge_spin = (0, 1)
    with DeePMDModelWrapper(live) as model:
        batch = _batch(model, 0, 2, cluster=cluster)
        batch.charge = batch.positions.new_zeros((2, 1))
        batch.spin = batch.positions.new_ones((2, 1))
        assert model(batch)["energy"][0].item() == 0
        batch.charge[0] = 1
        batch.spin[0] = 2
        with pytest.raises(ValueError, match=r"charge|folded"):
            model(batch)


@pytest.mark.native_ci
@pytest.mark.parametrize("key", ["node_embeddings", "site"])
def test_embedding_input_alias(key: str) -> None:
    """Both a configured input key and its backing storage must survive rejection."""
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["fitting_net"].update(numb_aparam=1)
    with DeePMDModelWrapper(build(config).to(_TEST_DEVICE), aparam_key=key) as model:
        batch = _batch(model, 3)
        rows = batch.positions.new_ones((3, 1))
        batch.add_key(key, [rows], level="node")
        if key != "node_embeddings":
            batch.add_key("node_embeddings", [batch[key]], level="node")
            batch.node_embeddings = batch[key].view_as(batch[key])
        with pytest.raises(ValueError, match="node_embeddings"):
            model.compute_embeddings(batch)
        torch.testing.assert_close(batch[key], rows)
        assert "graph_embeddings" not in batch
