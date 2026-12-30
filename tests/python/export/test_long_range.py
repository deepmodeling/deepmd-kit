# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freezing, compression and mesh deployment of long-range models."""

import copy
import pathlib

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    PME_MESH,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.kernels import long_range as long_range_kernels
from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.programs import (
    capabilities,
)
from deepmd.execution.programs.contract import (
    CanonicalStatus,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.export.snapshot import (
    compressed_export_unsupported_reason,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.models.long_range import (
    _config,
)
from ..models.long_range.reference import (
    _periodic_case,
)
from ..support.long_range import (
    OUTPUT_NAMES,
    _assert_inference_outputs,
    _batch,
    _compressible_config,
    _fused_config,
    _message_sensitive,
    _perturbed_model,
    _tensor,
)


def _freeze(
    path: pathlib.Path, config: dict, model: torch.nn.Module, lower_kind: str
) -> DeepPot:
    deserialize_to_file(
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
    if suffix == ".pte":
        # The pair topology follows the thirteen inputs of the graph lower.
        signature = torch.export.load(str(frozen)).graph_signature
        assert len(signature.user_inputs) == 13 + 3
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
        _assert_inference_outputs(actual, expected)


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
    if suffix == ".pt2" and not capabilities.mesh_freeze_supported():
        pytest.skip(f"torch {torch.__version__} cannot package the mesh evaluation")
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
        model = _message_sensitive(model)
    frozen = tmp_path / f"periodic_{kernel}_{grid_mode}{suffix}"
    dp = _freeze(frozen, config, model, "graph")
    assert dp.session.metadata["topologies"] == ["all_pairs", "pme_mesh"]
    mesh_model = copy.deepcopy(model)
    mesh_model.atomic_model.long_range.use_mesh_evaluation()
    coord, atype, box = _periodic_frames()
    for frame in (slice(0, 1), slice(0, 2)):
        expected = mesh_model(
            _tensor(coord[frame]),
            _tensor(atype[frame], torch.int64),
            box=_tensor(box[frame]),
            do_atomic_virial=True,
        )
        actual = dp.eval(
            coord[frame], box[frame], atype[frame], atomic=True, mixed_type=True
        )
        _assert_inference_outputs(actual, expected)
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
    np.testing.assert_allclose(
        actual[0], expected["energy"].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
    )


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
    if (
        periodic
        and not is_nvidia(env.DEVICE)
        and not capabilities.mesh_freeze_supported()
    ):
        pytest.skip(f"torch {torch.__version__} cannot package the mesh evaluation")
    states: list[list[float] | None] = [None]
    if blocks == 2:
        config = _fused_config(kernel, periodic, blocks=2)
    elif kernel == "les":
        config = _compressible_config(kernel, {"source": "charge_spin"})
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
        states = [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]]
    else:
        config = _compressible_config(kernel, constraint=None)
        config["long_range"]["periodic"] = periodic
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
    box = np.array([[[12.0, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]])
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
            target = expected[name].detach().cpu().numpy().reshape(value.shape)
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
def test_compressed_model_requires_fused_long_range(tmp_path: pathlib.Path) -> None:
    """A three-channel SOG projection cannot use the fused two-block readout."""
    config = _fused_config("sog", periodic=False, blocks=2)
    config["long_range"]["channels"] = 3
    reason = "fused long-range operator"
    model = get_model(config).to(env.DEVICE).eval()
    assert resolve_canonical_lower(model).status is not CanonicalStatus.REJECTED
    route = resolve_canonical_lower(model, as_compressed=True)
    assert route.status is CanonicalStatus.REJECTED
    assert route.reason is not None and reason in route.reason
    model.atomic_model.enable_compression(0.5)
    with pytest.raises(ValueError, match=reason):
        deserialize_to_file(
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
    config = _fused_config(kernel, periodic=False, blocks=2)
    config["long_range"]["channels"] = channels
    if charge_state:
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
        config["long_range"]["charge_constraint"] = {"source": "charge_spin"}
    model = get_model(config).to("cpu").eval()
    initial = resolve_canonical_lower(model, device=nvidia_target)
    assert initial.status is not CanonicalStatus.REJECTED
    before = compressed_export_unsupported_reason(model, device=nvidia_target)
    model.atomic_model.enable_compression(0.5)
    after = resolve_canonical_lower(model, device=nvidia_target)
    if channels == 1:
        assert before is None
        assert after.readout is ReadoutMode.FUSED
    else:
        assert before is not None and "fused long-range operator" in before
        assert after.status is CanonicalStatus.REJECTED and after.reason == before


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
    from deepmd.dpmodel.serialization import (
        CANONICAL_LOWER_KIND,
    )
    from deepmd.export.metadata import (
        archive_metadata,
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
    for kernels in (fused | composed, fused, composed):
        monkeypatch.setattr(
            long_range_kernels,
            "op_available",
            lambda kernels=kernels: "latent_charge_sum" in kernels,
        )
        monkeypatch.setattr(dpa4c_canonical, "operator_available", kernels.__contains__)
        fused_available = fused <= kernels
        route = resolve_canonical_lower(model, device=nvidia_target)
        assert route.status is CanonicalStatus.SELECTED
        assert route.evaluator == "dpa4c"
        assert route.readout is (
            ReadoutMode.FUSED if fused_available else ReadoutMode.COMPOSED
        )
        assert route.requires_source_csr is (not fused_available)
        metadata = archive_metadata(
            model,
            lower_kind=CANONICAL_LOWER_KIND,
            canonical_route=route,
        )
        assert metadata["canonical_requires_source_csr"] is (not fused_available)

    composed.remove("graph_fitting_energy_gradient")
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.evaluator != "dpa4c"
    assert "graph_fitting_energy_gradient" in route.reason


def test_mesh_freeze_version_guard(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a graph archive with mesh derivatives requires torch 2.12."""
    config = _config("les")
    config["long_range"]["periodic"] = True
    model = get_model(config)
    metadata = {"lower_input_kind": "graph", "topologies": [ALL_PAIRS, PME_MESH]}
    check = capabilities.check_mesh_freeze_torch_version
    monkeypatch.setattr(torch, "__version__", "2.11.0+cpu")
    check({**metadata, "topologies": [ALL_PAIRS]})
    check({**metadata, "lower_input_kind": "dpa_canonical"})
    with pytest.raises(RuntimeError, match=r"torch >= 2\.12"):
        deserialize_to_file(
            str(tmp_path / "periodic.pt2"),
            {"model": model.serialize(), "model_def_script": config},
            lower_kind="graph",
        )
    monkeypatch.setattr(torch, "__version__", "2.12.0")
    check(metadata)
