# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freezing, compression and mesh deployment of long-range models."""

import copy
import json
import pathlib
import zipfile

import numpy as np
import pytest
import torch

from deepmd.checkpoint import (
    read,
)
from deepmd.dpmodel.serialization import (
    model_to_array_records,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    deserialize_export_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.contract import (
    CanonicalStatus,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.kernels import long_range as long_range_kernels
from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.programs.archive import (
    decode_model_record,
    pme_mesh_spacing,
    read_archive,
)
from deepmd.execution.programs.layout import (
    graph_fields,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.export.compress import (
    compress_model,
)
from deepmd.export.serialization import (
    export_model_record,
    serialize_from_file,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)

from ...cases.data.long_range import (
    _periodic_case,
)
from ...cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from ...cases.models.long_range import (
    _config,
)
from ..support.dpa4_parity import (
    message_sensitive_descriptor,
)
from ..support.energy import (
    OUTPUT_NAMES,
    _assert_energy_outputs,
)
from ..support.long_range import (
    _batch,
    _compressible_config,
    _fused_config,
    _perturbed_model,
    _tensor,
)


def _freeze(
    path: pathlib.Path, config: dict, model: torch.nn.Module, lower_kind: str
) -> DeepPot:
    export_model_record(
        str(path),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind=lower_kind,
    )
    return DeepPot(str(path), auto_batch_size=False)


@pytest.mark.parametrize("suffix", [".pt2", ".pte"])
def test_frozen_model_matches_direct_forward(
    tmp_path: pathlib.Path, suffix: str
) -> None:
    """The pair topology follows variable atom counts, conditions and exclusions."""
    config = _config("les")
    frame = {}
    if suffix == ".pte":
        # Frame charges and atomic features have distinct roles and batch axes.
        config["long_range"]["charge_constraint"] = {
            "source": "fparam",
            "fparam_index": 0,
        }
        config["fitting_net"].update(numb_fparam=1, numb_aparam=1)
        config["pair_exclude_types"] = [[0, 1]]
        frame["fparam"] = np.array([[1.0], [-0.5], [2.0]])
    model = get_model(config).to(env.DEVICE).eval()
    frozen = tmp_path / f"long_range{suffix}"
    dp = _freeze(frozen, config, model, "graph")
    assert dp.session.metadata["topologies"] == ["all_pairs"]
    # The archive reports its lower and its per-atom virial, which
    # change-bias carries over.
    recorded = serialize_from_file(str(frozen))
    assert recorded["lower_input_kind"] == "graph"
    assert recorded["do_atomic_virial"]
    fields = [
        field["name"] for field in dp.session.metadata["program_layout"]["inputs"]
    ]
    assert fields == [
        *graph_fields(magnetic=False),
        "all_pairs_index",
        "all_pairs_vec",
        "all_pairs_mask",
    ]
    if suffix == ".pte":
        signature = torch.export.load(str(frozen)).graph_signature
        assert len(signature.user_inputs) == len(fields)
    for seed, nloc in ((7, 6), (8, 4)):
        coord, atype = _batch(seed=seed)
        coord, atype = coord[:, :nloc], atype[:, :nloc]
        if suffix == ".pte":
            rng = np.random.default_rng(seed)
            frame["aparam"] = rng.uniform(-1.0, 1.0, (*atype.shape, 1))
        expected = model(
            coord,
            atype,
            do_atomic_virial=True,
            **{key: _tensor(value) for key, value in frame.items()},
        )
        actual = dp.eval(
            coord.cpu().numpy(),
            None,
            atype.cpu().numpy(),
            atomic=True,
            mixed_type=True,
            **frame,
        )
        _assert_energy_outputs(actual, expected)


def _periodic_frames() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two frames of the periodic case, the second strained and shifted."""
    coord, atype, box = _periodic_case()
    strain = np.array([[1.04, 0.02, 0.0], [0.0, 0.97, 0.01], [0.03, 0.0, 1.02]])
    coord2 = np.concatenate([coord, coord @ strain.T + 0.3], axis=0)
    box2 = np.concatenate([box, box @ strain.T], axis=0)
    return coord2, np.concatenate([atype, atype], axis=0), box2


@pytest.mark.parametrize(
    ("descriptor", "kernel", "grid_mode", "suffix"),
    [
        ("dpa4", "les", "ragged", ".pt2"),
        ("dpa4c", "sog", "pme", ".pte"),
        ("dpa4c", "sog", "fixed", ".pt2"),
    ],
)
def test_periodic_frozen_model_matches_mesh_evaluation(
    tmp_path: pathlib.Path, descriptor: str, kernel: str, grid_mode: str, suffix: str
) -> None:
    """Cells use a dynamic mesh in every training mode, clusters use direct sums."""
    config = _config(kernel, descriptor=descriptor)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = grid_mode
    if grid_mode == "fixed":
        # Bounds that hold every wave number of the cells within the cutoff.
        config["long_range"]["k_grid_bounds"] = [14, 14, 14]
    model = get_model(config).to(env.DEVICE).eval()
    if descriptor == "dpa4":
        # A geometry-sensitive descriptor makes the archive evaluate its
        # descriptor computation instead of a constant read-out.
        model.atomic_model.descriptor = message_sensitive_descriptor(
            model.get_descriptor()
        )
    frozen = tmp_path / f"periodic_{kernel}_{grid_mode}{suffix}"
    dp = _freeze(frozen, config, model, "graph")
    assert dp.session.metadata["topologies"] == ["all_pairs", "pme_mesh"]
    mesh_model = copy.deepcopy(model)
    mesh_model.atomic_model.long_range.use_mesh_evaluation()
    reloaded = (
        deserialize_export_model(
            read_archive(str(frozen)).model_record(deployment=True)
        )
        .to(env.DEVICE)
        .eval()
    )
    assert reloaded.atomic_model.required_topologies() == ("all_pairs", "pme_mesh")
    assert (
        reloaded.atomic_model.topology_params()
        == dp.session.metadata["topology_params"]
    )
    coord, atype, box = _periodic_frames()
    for frame in (slice(0, 1), slice(0, 2)):
        expected = mesh_model(
            _tensor(coord[frame]),
            _tensor(atype[frame], torch.int64),
            box=_tensor(box[frame]),
            do_atomic_virial=True,
        )
        reloaded_out = reloaded(
            _tensor(coord[frame]),
            _tensor(atype[frame], torch.int64),
            box=_tensor(box[frame]),
            do_atomic_virial=True,
        )
        actual = dp.eval(
            coord[frame], box[frame], atype[frame], atomic=True, mixed_type=True
        )
        _assert_energy_outputs(actual, expected)
        _assert_energy_outputs(actual, reloaded_out)
        if frame.stop == 1:
            # Compare the deployed mesh with the original training grid.
            trained = model(
                _tensor(coord[frame]),
                _tensor(atype[frame], torch.int64),
                box=_tensor(box[frame]),
            )
            np.testing.assert_allclose(
                actual[0], trained["energy"].detach().cpu().numpy(), rtol=1e-5
            )
    cluster, cluster_type = _batch()
    expected = model(cluster, cluster_type)
    actual = dp.eval(
        cluster.cpu().numpy(), None, cluster_type.cpu().numpy(), mixed_type=True
    )
    _assert_energy_outputs(actual, expected, atomic=False)
    _assert_energy_outputs(actual, reloaded(cluster, cluster_type), atomic=False)
    # Explicit extraction and fine-tuning still observe the source training grid.
    recorded = serialize_from_file(str(frozen))
    assert "topologies" not in recorded
    assert "topology_params" not in recorded
    assert recorded["model"]["long_range"]["k_grid_mode"] == grid_mode
    if grid_mode == "fixed":
        assert recorded["model"]["long_range"]["k_grid_bounds"] == [14, 14, 14]
    checkpoint = tmp_path / "source.pt"
    torch.save(ModelState(model, config).state_dict(), checkpoint)
    ft_model, _ = TrainingSource.from_path(
        str(checkpoint), mode="finetune"
    ).restore_finetune_model("Default")
    assert ft_model.atomic_model.long_range.k_grid_mode == grid_mode
    if grid_mode == "fixed":
        np.testing.assert_array_equal(
            ft_model.atomic_model.long_range.k_grid_bounds.cpu().numpy(),
            [14, 14, 14],
        )


@pytest.mark.parametrize(
    ("kernel", "grid_mode"),
    [
        ("les", "ragged"),
        ("sog", "fixed"),
    ],
)
def test_deployed_mesh_and_checkpoint_grid(
    tmp_path: pathlib.Path, kernel: str, grid_mode: str
) -> None:
    """The periodic deployment evaluates its declared PME mesh.

    The original training grid and the deployed PME mesh produce clearly
    distinct energies, forces and virials on the two strained non-orthogonal
    frames, while the archive stores a single copy of the weights and
    preserves the source grid for explicit extraction.
    """
    config = _config(kernel, descriptor="dpa4c")
    config["long_range"].update(
        periodic=True,
        k_grid_mode=grid_mode,
        pme_order=4,
        pme_spacing=1.2,
    )
    if grid_mode == "fixed":
        config["long_range"]["k_grid_bounds"] = [2, 2, 2]
    model = get_model(config).to(env.DEVICE).eval()

    # The training checkpoint retains its source grid.
    checkpoint = tmp_path / f"source_{kernel}_{grid_mode}.pt"
    torch.save(
        {"model": ModelState(model, model_params=config).state_dict()}, checkpoint
    )
    restored = read(checkpoint).restore().eval()
    restored.to(env.DEVICE)
    assert restored.atomic_model.long_range.k_grid_mode == grid_mode

    frozen = tmp_path / f"discrim_{kernel}_{grid_mode}.pte"
    dp = _freeze(frozen, config, model, "graph")
    with zipfile.ZipFile(frozen) as archive:
        extra = sorted(name for name in archive.namelist() if "/extra/" in name)
    assert extra == [
        "model/extra/metadata.json",
        "model/extra/model.json",
        "model/extra/model_def_script.json",
    ]
    assert dp.session.metadata["topologies"] == ["all_pairs", "pme_mesh"]
    assert dp.session.metadata["topology_params"] == {"pme_mesh": {"spacing": 1.2}}

    reloaded = (
        deserialize_export_model(
            read_archive(str(frozen)).model_record(deployment=True)
        )
        .to(env.DEVICE)
        .eval()
    )
    assert reloaded.atomic_model.required_topologies() == ("all_pairs", "pme_mesh")
    assert reloaded.atomic_model.topology_params() == {"pme_mesh": {"spacing": 1.2}}
    assert reloaded.atomic_model.long_range.k_grid_mode == "pme"
    assert reloaded.atomic_model.long_range.pme_order == 4

    coord, atype, box = _periodic_frames()
    with InferenceSession(reloaded) as session:
        for frame in (slice(0, 1), slice(0, 2)):
            c_t = _tensor(coord[frame])
            a_t = _tensor(atype[frame], torch.int64)
            b_t = _tensor(box[frame])
            if grid_mode == "fixed":
                with pytest.warns(UserWarning, match="truncated"):
                    trained = model(c_t, a_t, box=b_t, do_atomic_virial=True)
                    ckpt_out = restored(c_t, a_t, box=b_t, do_atomic_virial=True)
            else:
                trained = model(c_t, a_t, box=b_t, do_atomic_virial=True)
                ckpt_out = restored(c_t, a_t, box=b_t, do_atomic_virial=True)
            actual = dp.eval(
                coord[frame], box[frame], atype[frame], atomic=True, mixed_type=True
            )
            # Confirm the original model and deployed PME are numerically distinct.
            for index, key in enumerate(("energy", "force", "virial")):
                reference = trained[key].detach().cpu().numpy()
                gap = np.max(np.abs(actual[index].reshape(reference.shape) - reference))
                assert gap > 1e-2, (kernel, grid_mode, frame, key, gap)
                torch.testing.assert_close(ckpt_out[key], trained[key])
            reloaded_out = reloaded(c_t, a_t, box=b_t, do_atomic_virial=True)
            _assert_energy_outputs(actual, reloaded_out)
            sess_out = session.eval(coord[frame], box[frame], atype[frame], atomic=True)
            _assert_energy_outputs(
                tuple(sess_out[name] for name in OUTPUT_NAMES), reloaded_out
            )

    # Explicit source record extraction remains unchanged.
    extracted = serialize_from_file(str(frozen))
    assert "topologies" not in extracted
    assert "topology_params" not in extracted
    assert extracted["model"]["long_range"]["k_grid_mode"] == grid_mode
    assert dp.serialize()["long_range"]["k_grid_mode"] == grid_mode
    if grid_mode == "fixed":
        assert extracted["model"]["long_range"]["k_grid_bounds"] == [2, 2, 2]

    # Fine-tuning and restore_network=True recover the source training definition.
    ft_source = TrainingSource.from_path(str(checkpoint), mode="finetune")
    ft_model, ft_params = ft_source.restore_finetune_model("Default")
    assert ft_params["long_range"]["k_grid_mode"] == grid_mode
    assert ft_model.atomic_model.long_range.k_grid_mode == grid_mode
    if grid_mode == "fixed":
        np.testing.assert_array_equal(
            ft_model.atomic_model.long_range.k_grid_bounds.cpu().numpy(), [2, 2, 2]
        )
        assert any(k.endswith("k_grid_bounds") for k in ft_source.model_state)
    deploy_record = read_archive(str(frozen)).model_record(deployment=True)
    network_only = deserialize_export_model(deploy_record, restore_network=True)
    assert network_only.atomic_model.long_range.k_grid_mode == grid_mode
    dp.close()


def test_deployment_mesh_restoration_boundaries() -> None:
    """Bridged unsized fixed grids restore PME cleanly and invalid metadata fails fast."""
    config = _config("les", descriptor="dpa4c")
    config.update(type_map=["O", "H"], bridging_method="ZBL")
    config["long_range"].update(
        periodic=True,
        k_grid_mode="fixed",
        decouple_k_grid=True,
        pme_order=4,
    )
    model = get_model(config).to("cpu").eval()
    learned, _ = model.atomic_model.fused_decomposition()
    with torch.no_grad():
        learned.long_range.kernel.log_alpha.fill_(float(np.log(0.25)))
    expected_spacing = learned.long_range.mesh_spacing()
    model_json = json.dumps(model_to_array_records({"model": model.serialize()}))
    metadata = {
        "lower_input_kind": "graph",
        "bounded_neighbors": False,
        "do_atomic_virial": True,
        "topologies": ["all_pairs", "pme_mesh"],
        "topology_params": {"pme_mesh": {"spacing": expected_spacing}},
    }

    deploy_record = decode_model_record(model_json, metadata, deployment=True)
    restored = deserialize_export_model(deploy_record).to(env.DEVICE).eval()
    assert restored.atomic_model.required_topologies() == ("all_pairs", "pme_mesh")
    assert restored.atomic_model.topology_params() == {
        "pme_mesh": {"spacing": expected_spacing}
    }
    coord, atype, box = _periodic_frames()
    out = restored(
        torch.tensor(coord, dtype=torch.float64, device=env.DEVICE),
        torch.tensor(atype, dtype=torch.int64, device=env.DEVICE),
        box=torch.tensor(box, dtype=torch.float64, device=env.DEVICE),
    )
    assert torch.isfinite(out["energy"]).all()

    source_record = decode_model_record(model_json, metadata)
    assert "topologies" not in source_record
    source_model = deserialize_export_model(source_record, restore_network=True)
    source_lr = source_model.atomic_model.fused_decomposition()[0].long_range
    assert source_lr.k_grid_mode == "fixed"
    assert source_lr.needs_grid_stats() is True
    assert source_lr.decouple_k_grid is True

    # A non-periodic model rejects deployment metadata declaring a PME mesh.
    non_periodic = get_model(_config("les", descriptor="dpa4c")).to("cpu").eval()
    non_periodic_json = json.dumps(
        model_to_array_records({"model": non_periodic.serialize()})
    )
    with pytest.raises(ValueError, match="no periodic module"):
        deserialize_export_model(
            decode_model_record(non_periodic_json, metadata, deployment=True)
        )

    for bad_meta in (
        {"topologies": "pme_mesh"},
        {"topologies": ["pme_mesh"]},
        {"topologies": ["pme_mesh"], "topology_params": {"pme_mesh": {"spacing": 0.0}}},
        {
            "topologies": ["pme_mesh"],
            "topology_params": {"pme_mesh": {"spacing": True}},
        },
        {
            "topologies": ["pme_mesh"],
            "topology_params": {"pme_mesh": {"spacing": float("nan")}},
        },
    ):
        with pytest.raises(ValueError):
            pme_mesh_spacing(bad_meta)


def test_mixed_tables_restore_frame_charge(tmp_path: pathlib.Path) -> None:
    """A conversion-only embedding restores the dynamic long-range constraint."""
    attention = copy.deepcopy(SMALL_DPA1_CONFIG)
    attention["descriptor"].update(
        tebd_input_mode="strip",
        attn_layer=2,
        smooth_type_embedding=False,
        precision="float32",
    )
    attention["fitting_net"]["precision"] = "float32"
    charged = _compressible_config("les", {"source": "charge_spin"})
    charged["type_map"] = attention["type_map"]
    charged["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config = {
        "type": "linear_ener",
        "type_map": attention["type_map"],
        "models": [attention, charged],
        "weights": "mean",
    }
    reference = get_model(config).to(env.DEVICE).eval()
    path = str(tmp_path / "mixed.pte")
    compress_model(copy.deepcopy(reference), path, model_def_script=config)
    checkpoint = tmp_path / "mixed.pt"
    torch.save(ModelState(reference, config).state_dict(), checkpoint)
    source = TrainingSource.from_path(str(checkpoint), mode="finetune")
    restored, _ = source.restore_finetune_model("Default")
    restored.to(env.DEVICE).eval()
    coord = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=np.float64)
    types = np.array([[0, 1, 1]])
    args = _tensor(coord), _tensor(types, torch.int64)
    neutral = reference(*args)["energy"]
    state = np.array([[1.0, 2.0]])
    expected = reference(*args, charge_spin=_tensor(state))
    assert (expected["energy"] - neutral).abs().max() > 1e-2
    actual = restored(*args, charge_spin=_tensor(state))
    torch.testing.assert_close(actual, expected)
    with DeepPot(path) as deployed:
        output = deployed.eval(coord, None, types, charge_spin=state)
        _assert_energy_outputs(output, expected, atomic=False, tol=1e-5)


@pytest.mark.parametrize(
    ("kernel", "blocks", "periodic", "bridged"),
    [
        ("les", 1, False, False),  # Folded total charge, switched twice.
        ("sog", 1, False, True),  # Three channels and ZBL require the graph lower.
        ("sog", 1, True, False),  # Composed readout on the mesh and on a cluster.
        ("les", 2, True, True),  # Fused bridge and message passing on the mesh.
        ("sog", 2, False, False),  # Scalar SOG projection through both blocks.
    ],
)
def test_compressed_frozen_model_matches_uncompressed(
    tmp_path: pathlib.Path, kernel: str, blocks: int, periodic: bool, bridged: bool
) -> None:
    """Compression preserves the pair and learned contributions and their derivatives."""
    states: list[list[float] | None] = [None]
    if blocks == 2:
        config = _fused_config(kernel, periodic, dual_block=True)
    elif kernel == "les":
        config = _compressible_config(kernel, {"source": "charge_spin"})
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
        states = [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]]
    else:
        config = _compressible_config(kernel, constraint=None)
        config["long_range"]["periodic"] = periodic
    if periodic:
        # At 1.2 Å spacing, a 9.6 Å lattice vector needs eight points.
        # Rounding the cell to the compressed edge precision would select ten.
        config["long_range"]["pme_spacing"] = 1.2
    if bridged:
        config.update(type_map=["O", "H"], bridging_method="ZBL")
    composed = config["long_range"]["channels"] > 1
    model = _perturbed_model(config)
    reference = copy.deepcopy(model)
    if periodic:
        learned, potential = reference.atomic_model.fused_decomposition()
        assert (potential is not None) == bridged
        learned.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    dp = _freeze(tmp_path / "compressed.pt2", config, model, "auto")
    # The composition needs source CSR and cannot include an analytical pair term.
    canonical = is_nvidia(env.DEVICE) and not (bridged and composed)
    metadata = dp.session.metadata
    assert metadata["lower_input_kind"] == ("dpa_canonical" if canonical else "graph")
    if canonical:
        assert metadata["canonical_requires_source_csr"] is composed

    rng = np.random.default_rng(3)
    box = np.array([[[9.6, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]])
    cluster = rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0
    atype = rng.integers(0, 2, (1, 40))
    samples = [(cluster, None, state) for state in states]
    if periodic:
        positions = rng.uniform(0.0, 1.0, (1, 40, 3)) @ box[0]
        samples.append((positions, box, None))

    # The charged cluster on the graph lower amplifies the tabulation error.
    tolerance = 5e-4 if blocks == 1 and not periodic and not canonical else 2e-5
    for coord, cell, state in samples:
        condition = {} if state is None else {"charge_spin": np.array([state])}
        expected = reference(
            _tensor(coord),
            _tensor(atype, torch.int64),
            box=None if cell is None else _tensor(cell),
            do_atomic_virial=True,
            **{key: _tensor(value) for key, value in condition.items()},
        )
        actual = dp.eval(coord, cell, atype, atomic=True, **condition)
        for name, value in zip(OUTPUT_NAMES, actual, strict=True):
            target = expected[name].detach().cpu().numpy()
            assert value.shape == target.shape, name
            scale = np.abs(target).max()
            if blocks == 2 and name == "energy":
                # Atomic energies of opposite signs can cancel in the frame sum.
                scale = expected["atom_energy"].detach().abs().sum().item()
            error = np.abs(value - target).max()
            assert error <= tolerance * scale + 1e-5, (name, state, error, scale)
    if periodic:
        with pytest.raises((ValueError, RuntimeError), match=r"no volume|singular"):
            dp.eval(positions, np.zeros((1, 9)), atype)


@pytest.mark.skipif(
    not is_nvidia(env.DEVICE), reason="the compact canonical path requires NVIDIA"
)
def test_composed_energy_readout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tensor energy head preserves child and parent biases on owned nodes."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    child = _fused_config("les", False)
    child["fitting_net"]["precision"] = "float64"
    child["long_range"]["charge_net"]["precision"] = "float32"
    config = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "models": [child],
        "weights": "sum",
    }
    model = get_model(config).to(env.DEVICE).eval()
    atomic = model.atomic_model
    learned = atomic.models[0]
    with torch.no_grad():
        atomic.out_bias.fill_(1.5)
        learned.out_bias.fill_(-0.25)
        learned.fitting_net.bias_atom_e.fill_(0.2)
    coord, atype = _batch(seed=12)
    reference = model(coord, atype, do_atomic_virial=True)
    atomic.enable_compression(0.5)
    with (
        DeepPot(model, auto_batch_size=False) as live,
        _freeze(tmp_path / "energy.pt2", config, model, "auto") as frozen,
    ):
        for potential in (live, frozen):
            assert potential.metadata["canonical_evaluator"] == "dpa4c"
            assert potential.metadata["canonical_requires_source_csr"]
            values = potential.eval(
                coord.cpu().numpy(),
                None,
                atype.cpu().numpy(),
                atomic=True,
                mixed_type=True,
            )
            _assert_energy_outputs(values, reference, tol=2e-5)


@pytest.mark.skipif(
    not is_nvidia(env.DEVICE), reason="the compact canonical path requires NVIDIA"
)
def test_compressed_model_requires_fused_long_range(tmp_path: pathlib.Path) -> None:
    """A three-channel SOG projection cannot use the fused two-block readout."""
    config = _fused_config("sog", periodic=False, dual_block=True)
    config["long_range"]["channels"] = 3
    reason = "fused long-range operator"
    model = get_model(config).to(env.DEVICE).eval()
    assert resolve_canonical_lower(model).status is not CanonicalStatus.REJECTED
    model.atomic_model.enable_compression(0.5)
    with pytest.raises(ValueError, match=reason):
        export_model_record(
            str(tmp_path / "three_channels.pt2"),
            {"model": model.serialize(), "model_def_script": config},
            lower_kind="auto",
        )


@pytest.mark.parametrize(
    ("kernel", "channels", "charge_state"),
    [("les", 1, False), ("sog", 3, False), ("les", 1, True)],
)
def test_compressed_export_accounts_for_charge_folding(
    nvidia_target: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    kernel: str,
    channels: int,
    charge_state: bool,
) -> None:
    """The CUDA deployment check anticipates the folded charge state and readout.

    A second block requires fused force assembly. The scalar projection is
    supported, including a charge constraint folded by compression. Three
    channels require the composed readout, which only serves a single block.
    """
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    monkeypatch.setattr(long_range_kernels, "op_available", lambda: True)
    config = _fused_config(kernel, periodic=False, dual_block=True)
    config["long_range"]["channels"] = channels
    if charge_state:
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
        config["long_range"]["charge_constraint"] = {"source": "charge_spin"}
    model = get_model(config).to("cpu").eval()
    initial = resolve_canonical_lower(model, device=nvidia_target)
    assert initial.status is not CanonicalStatus.REJECTED
    before = resolve_canonical_lower(model, device=nvidia_target, as_compressed=True)
    model.atomic_model.enable_compression(0.5)
    after = resolve_canonical_lower(model, device=nvidia_target)
    if channels == 1:
        assert before.status is not CanonicalStatus.REJECTED
        assert after.readout is ReadoutMode.FUSED
    else:
        assert before.status is CanonicalStatus.REJECTED
        assert "fused long-range operator" in before.reason
        assert (
            after.status is CanonicalStatus.REJECTED and after.reason == before.reason
        )


def test_compressing_the_descriptor_alone_is_rejected() -> None:
    """A folded descriptor and a constraint reading the condition are rejected."""
    config = _config("les", constraint={"source": "charge_spin"})
    config["descriptor"].update(
        n_radial=8,
        precision="float32",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    config["fitting_net"]["precision"] = "float32"
    model = get_model(config).to(env.DEVICE).eval()
    model.atomic_model.descriptor.enable_compression(0.5)
    coord, atype = _batch()
    with pytest.raises(ValueError, match="folds the charge/spin condition"):
        model(coord[:1], atype[:1])


def test_canonical_operator_requirements(
    nvidia_target: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the explicit long-range composition needs the source CSR and pullback."""
    from deepmd.execution.programs.metadata import (
        program_metadata,
    )

    config = _compressible_config("les")
    config["long_range"]["charge_net"]["precision"] = "float32"
    model = get_model(config).to("cpu").eval()
    model.atomic_model.enable_compression(0.5)
    fused = {"dpa4c_canonical_compress_long_range_energy_force"}
    composed = {
        "dpa4c_canonical_compress",
        "dpa4c_canonical_compress_backward_inplace",
        "graph_fitting_energy_gradient",
        "canonical_edge_force_virial",
        "frame_scalar_sum",
        "latent_charge_sum",
    }
    for kernels, expected in (
        (fused | composed, ReadoutMode.FUSED),
        (fused, ReadoutMode.FUSED),
        (composed, ReadoutMode.COMPOSED),
        (composed - {"graph_fitting_energy_gradient"}, ReadoutMode.COMPOSED),
        (composed - {"dpa4c_canonical_compress_backward_inplace"}, None),
    ):
        monkeypatch.setattr(
            long_range_kernels,
            "op_available",
            lambda kernels=kernels: "latent_charge_sum" in kernels,
        )
        monkeypatch.setattr(dpa4c_canonical, "operator_available", kernels.__contains__)
        route = resolve_canonical_lower(model, device=nvidia_target)
        if expected is None:
            assert route.evaluator != "dpa4c"
            assert "dpa4c_canonical_compress_backward_inplace" in route.reason
            continue
        assert route.status is CanonicalStatus.SELECTED
        assert route.evaluator == "dpa4c"
        assert route.readout is expected
        tensor_fitting = (
            expected is ReadoutMode.COMPOSED
            and "graph_fitting_energy_gradient" not in kernels
        )
        assert (route.fitting is ReadoutMode.COMPOSED) == tensor_fitting
        assert route.requires_source_csr is (expected is ReadoutMode.COMPOSED)
        metadata = program_metadata(model, canonical_route=route)
        assert metadata["canonical_requires_source_csr"] is (
            expected is ReadoutMode.COMPOSED
        )
