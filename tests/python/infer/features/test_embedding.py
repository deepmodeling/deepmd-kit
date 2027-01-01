# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import os
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.kernels.device.nv.readout import dpa4c as graph_compress
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from tests.cases.model_inputs.parameters import (
    perturb_weights,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.python.infer.features.conditions import (
    _APARAM,
    _ATYPES,
    _CELLS,
    _CHARGE_SPIN,
    _COORDS,
    _DPA4_CONFIG,
    _FEATURES,
    _FPARAM,
    _SE_A_DESCRIPTOR,
    _assert_embeddings_close,
)
from tests.python.infer.features.conditions import dpa4_checkpoint as dpa4_checkpoint
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)

_DPA4C_CONFIG = {
    "type_map": ["O", "H", "He"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "channels": 16,
        "lmax": 2,
        "n_radial": 8,
        "radial_modes": 2,
        "precision": "float64",
        "seed": 7,
    },
    "fitting_net": {"neuron": [16, 16], "precision": "float64", "seed": 7},
}


_DPA4C_BRIDGED_CONFIG = {
    **_DPA4C_CONFIG,
    "atom_exclude_types": [2],
    "bridging_method": "zbl",
}


_DPA4_CONDITIONS = {
    "fparam": _FPARAM,
    "aparam": _APARAM,
    "charge_spin": _CHARGE_SPIN,
}


_DPA1_DESCRIPTOR = {
    "type": "dpa1",
    "sel": 30,
    "rcut": 4.0,
    "rcut_smth": 0.5,
    "neuron": [4, 8],
    "axis_neuron": 2,
    "attn_layer": 0,
    "precision": "float64",
    "seed": 1,
}


_DPA2_DESCRIPTOR = {
    "type": "dpa2",
    "repinit": {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "nsel": 30,
        "neuron": [4, 8],
        "axis_neuron": 2,
        "tebd_input_mode": "concat",
    },
    "repformer": {
        "rcut": 3.0,
        "rcut_smth": 0.5,
        "nsel": 20,
        "nlayers": 2,
        "g1_dim": 8,
        "g2_dim": 4,
        "attn2_hidden": 4,
        "attn2_nhead": 1,
        "attn1_hidden": 4,
        "attn1_nhead": 1,
        "axis_neuron": 2,
    },
    "precision": "float64",
    "seed": 1,
}


def test_dpa4_embedding_exclusions_and_padding(dpa4_checkpoint: Path) -> None:
    """Single frames and batches agree with explicit all-pairs graph evaluation."""
    frames = AtomicFrames(
        _COORDS,
        _ATYPES,
        pbc=True,
        cell=_CELLS.reshape(-1, 3, 3),
        conditions=_DPA4_CONDITIONS,
    )
    with infer.open_session(dpa4_checkpoint) as session:
        actual = session.predict(frames, features=_FEATURES)
        for key in _FEATURES:
            single = session.predict(frames, features=(key,), batch_size=1)
            np.testing.assert_allclose(single[key], actual[key], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(actual.valid("atomic_feature"), _ATYPES >= 0)
    np.testing.assert_array_equal(
        actual.contributions("structural_feature"), _ATYPES == 0
    )
    atomic = actual["atomic_feature"]
    assert np.abs(atomic[0, _ATYPES[0] == 1]).max() > 1e-3
    np.testing.assert_allclose(
        actual["structural_feature"], atomic[:, :2].sum(axis=1), rtol=1e-12
    )
    assert not actual["descriptor"][1, -1].any() and not atomic[1, -1].any()

    model = build(normalize_model(_DPA4_CONFIG)).to(device="cpu", dtype=torch.float64)
    perturb_weights(model, seed=3, scale=0.05)
    types = torch.from_numpy(_ATYPES)
    graph = build_neighbor_graph(
        torch.from_numpy(_COORDS),
        types,
        torch.from_numpy(_CELLS),
        model.get_rcut(),
        canonicalize=True,
    )
    with torch.no_grad():
        expected = model.eval().atomic_model.forward_common_embedding_graph(
            graph,
            types.reshape(-1),
            fparam=torch.from_numpy(_FPARAM),
            aparam=torch.from_numpy(_APARAM.reshape(-1, 1)),
            charge_spin=torch.from_numpy(_CHARGE_SPIN),
        )
    for key in _FEATURES:
        np.testing.assert_allclose(
            actual[key],
            expected[key].numpy().reshape(actual[key].shape),
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.native_ci
@pytest.mark.skipif(
    not graph_compress.op_available(),
    reason="the compressed DPA4C operator is not built",
)
@pytest.mark.parametrize(
    ("dim_aparam", "periodic", "split"), [(0, False, False), (1, True, True)]
)
def test_compressed_empty_frames(
    dim_aparam: int, periodic: bool, split: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compressed zero-node frames retain feature widths across batch boundaries."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    config = copy.deepcopy(_DPA4C_CONFIG)
    config["descriptor"].update(channels=8, precision="float32")
    config["fitting_net"].update(
        precision="float32", numb_fparam=1, numb_aparam=dim_aparam
    )
    model = build(normalize_model(config)).eval()
    descriptor_model = model.get_descriptor()
    descriptor_model.enable_compression(1.4, table_stride_1=0.01)
    nframes = 2
    conditions = {"fparam": _FPARAM}
    if dim_aparam:
        conditions["aparam"] = np.empty((nframes, 0, dim_aparam))
    frames = AtomicFrames(
        np.empty((nframes, 0, 3)),
        np.empty(0, dtype=np.int32),
        pbc=periodic,
        cell=_CELLS.reshape(-1, 3, 3) if periodic else None,
        conditions=conditions,
    )
    with (
        infer.open_session(model) as session,
        mock.patch.object(
            torch.ops.deepmd,
            "dpa4c_graph_compress",
            wraps=torch.ops.deepmd.dpa4c_graph_compress,
        ) as kernel,
    ):
        result = session.predict(
            frames, features=_FEATURES, batch_size=1 if split else nframes
        )
    assert kernel.call_count == (nframes if split else 1)
    assert result["descriptor"].shape == (nframes, 0, descriptor_model.get_dim_out())
    dim_hidden = config["fitting_net"]["neuron"][-1]
    assert result["atomic_feature"].shape == (nframes, 0, dim_hidden)
    assert result["structural_feature"].shape == (nframes, dim_hidden)
    assert all(result[key].dtype == np.float64 for key in _FEATURES)
    np.testing.assert_array_equal(result["structural_feature"], 0.0)


def test_linear_embedding_provider(tmp_path: Path) -> None:
    """Only a learned term supplies features, even when a table comes first."""
    table = tmp_path / "pair.txt"
    np.savetxt(table, [[0, 1], [1, 0.5], [2, 0.25], [3, 0]])
    pair = {"type": "pairtab", "tab_file": str(table), "rcut": 3.0, "sel": 8}
    params = {"type": "linear_ener", "type_map": ["O"], "models": [pair]}
    model = build(params).eval()
    frames = AtomicFrames(_COORDS[:1], np.zeros_like(_ATYPES[0]))
    with infer.open_session(model) as session:
        assert not session.feature_specs
        with pytest.raises(ValueError, match="descriptor"):
            session.prepare(features=_FEATURES)

    learned = {
        "descriptor": _DPA1_DESCRIPTOR,
        "fitting_net": {"neuron": [8], "seed": 1},
    }
    model = build({**params, "models": [pair, learned]}).eval()
    with infer.open_session(model) as session:
        result = session.predict(frames, features=_FEATURES)
    np.testing.assert_allclose(
        result["structural_feature"], result["atomic_feature"].sum(axis=1)
    )


def test_unimol_embedding_depends_on_fitting() -> None:
    """Only the energy fitting provides a shared output layer input."""
    params = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "unimol",
            "encoder_layers": 1,
            "encoder_embed_dim": 8,
            "encoder_ffn_embed_dim": 16,
            "encoder_attention_heads": 2,
            "virtual_token_position": "origin",
            "seed": 1,
        },
        "fitting_net": {"type": "unimol_pretrain", "attention_heads": 2, "seed": 1},
    }
    model = build(params).eval()
    frames = AtomicFrames(_COORDS[:1], _ATYPES[0])
    with infer.open_session(model) as session:
        result = session.predict(frames, features=("descriptor",))
        assert result["descriptor"].shape == (1, 6, 8)
        with pytest.raises(ValueError, match="atomic_feature"):
            session.prepare(features=_FEATURES)

    params["fitting_net"] = {"neuron": [], "seed": 1}
    model = build(params).eval()
    with infer.open_session(model) as session:
        result = session.predict(frames, features=_FEATURES)
    np.testing.assert_allclose(result["atomic_feature"], result["descriptor"])


def test_spin_embedding_rejected(tmp_path: Path) -> None:
    """A spin-conditioned model cannot extract embeddings from geometry alone."""
    spin = {"scheme": "native", "use_spin": [True, False, False]}
    model = build({**_DPA4C_CONFIG, "spin": spin}).eval()
    with (
        infer.open_session(model) as session,
        pytest.raises(ValueError, match="nonmagnetic"),
    ):
        infer.write_embeddings(session, tmp_path, tmp_path / "features.h5")


@pytest.mark.parametrize(
    "descriptor", [_DPA1_DESCRIPTOR, _DPA2_DESCRIPTOR], ids=["dpa1", "dpa2"]
)
def test_bounded_embedding(descriptor: dict) -> None:
    """A finite neighborhood changes the descriptor under slot pressure."""
    params = normalize_model(
        {
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "fitting_net": {"neuron": [8], "seed": 1},
        }
    )
    model = build(copy.deepcopy(params)).eval()
    # Periodic images in the smaller cell exceed the selection limits.
    frames = AtomicFrames(
        _COORDS[:1] / 2, _ATYPES[0], pbc=True, cell=_CELLS[0].reshape(3, 3) / 2
    )
    with infer.open_session(model) as session:
        full = session.predict(frames, features=("descriptor",))
    model.get_descriptor().select_ranked_neighbors()
    with infer.open_session(model) as session:
        bounded = session.predict(frames, features=_FEATURES)
        isolated = session.predict(frames, features=("descriptor",))
    assert not np.allclose(bounded["descriptor"], full["descriptor"])
    np.testing.assert_allclose(bounded["descriptor"], isolated["descriptor"])


@pytest.mark.parametrize(
    ("descriptor", "fitting_type", "atom_exclude_types"),
    [
        pytest.param(_SE_A_DESCRIPTOR, "ener", [1], id="se-a-energy"),
        pytest.param(_DPA2_DESCRIPTOR, "ener", [], id="dpa2-energy"),
        pytest.param(_DPA1_DESCRIPTOR, "dipole", [], id="dpa1-dipole"),
        pytest.param(_DPA1_DESCRIPTOR, "polar", [], id="dpa1-polar"),
    ],
)
def test_graph_descriptors_and_tensor_fittings(
    descriptor: dict,
    fitting_type: str,
    atom_exclude_types: list[int],
    tmp_path: Path,
) -> None:
    """Compare real atoms and structural sums with independent CPU predictions.

    The reference evaluator at ff78ea256 reads these perturbed weights via
    the portable model record and evaluates the two frames in double precision.
    Dipole and polarizability share the same hidden layers and input features.
    In the first frame both nearest neighbors of each oxygen are hydrogens.
    SE-A selects candidates before assigning type slots, leaving the oxygen
    slot vacant despite the other oxygen being in range.
    """
    model_params = normalize_model(
        {
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "atom_exclude_types": atom_exclude_types,
            "fitting_net": {
                "type": fitting_type,
                "neuron": [8, 8],
                "precision": "float64",
                "seed": 1,
            },
        }
    )
    model = build(copy.deepcopy(model_params)).to(torch.float64)
    perturb_weights(model, seed=3, scale=0.05)
    path = str(tmp_path / "model.pt")
    _save_pt_checkpoint(model.eval(), copy.deepcopy(model_params), path)
    frames = AtomicFrames(_COORDS, _ATYPES, pbc=True, cell=_CELLS.reshape(-1, 3, 3))
    with infer.open_session(path, device="cpu") as session:
        result = session.predict(frames, features=_FEATURES)
    actual = tuple(result[key] for key in _FEATURES)
    assert all(value.dtype == np.float64 for value in actual)
    real = _ATYPES >= 0
    np.testing.assert_array_equal(actual[0][~real], 0.0)
    np.testing.assert_array_equal(actual[1][~real], 0.0)
    with np.load(Path(__file__).with_name("embedding_reference.npz")) as reference:
        expected = tuple(
            reference[f"{descriptor['type']}_{name}"]
            for name in ("descriptor", "atomic_feature", "structural_feature")
        )
    _assert_embeddings_close(
        (actual[0][real], actual[1][real], actual[2]), expected, rtol=1e-10, atol=1e-12
    )
    excluded = np.isin(_ATYPES, atom_exclude_types)
    if atom_exclude_types:
        assert np.abs(actual[1][excluded]).max() > 1e-3
    counted = np.where((real & ~excluded)[..., None], actual[1], 0.0)
    np.testing.assert_allclose(actual[2], counted.sum(axis=1), rtol=1e-12, atol=1e-12)


class TestDPA4CEmbedding:
    """DPA4C embeddings against the energy forward of the same model."""

    @pytest.fixture(autouse=True)
    def _models(self, tmp_path: Path) -> None:
        params = normalize_model(_DPA4C_CONFIG)
        self.plain = build(copy.deepcopy(params)).eval()
        perturb_weights(self.plain, seed=11, scale=0.05)
        self.plain_path = str(tmp_path / "plain.pt")
        _save_pt_checkpoint(self.plain, params, self.plain_path)
        # A jittered cubic lattice holding every type, whose pairs all lie
        # beyond the data edges of the contact clamp.
        grid = np.stack(np.meshgrid(*(np.arange(2),) * 3, indexing="ij"), axis=-1)
        jitter = np.random.default_rng(1).uniform(-0.3, 0.3, (8, 3))
        self.coord = ((grid.reshape(8, 3) + 0.5) * 3.0 + jitter).reshape(1, 8, 3)
        self.atype = np.array([0, 2, 1, 1, 0, 2, 1, 0], dtype=np.int32)
        self.frames = AtomicFrames(
            self.coord, self.atype, pbc=True, cell=_CELLS[0].reshape(3, 3)
        )

    def test_atomic_feature_reproduces_the_atomic_energy(self) -> None:
        """The output layer maps the atomic feature to the atomic energy.

        The fitting output of an atom is its output layer applied to the
        atomic feature plus a per-type bias, so the residual of the atomic
        energy depends on the atom type alone. The fused fitting operator is
        made available, since an embedding forward keeps the reference
        network wherever that operator would serve the energy.
        """
        with infer.open_session(self.plain_path) as session:
            atom_energy = session.predict(self.frames, outputs=("atom_energy",))[
                "atom_energy"
            ]
            with (
                mock.patch.dict(os.environ, DP_CUDA_INFER="1"),
                mock.patch(
                    "deepmd.execution.kernels.readout.fitting.op_available",
                    return_value=True,
                ),
                mock.patch(
                    "deepmd.execution.kernels.readout.fitting.fitting_layout",
                    side_effect=AssertionError("Embedding must skip fused fitting"),
                ),
            ):
                result = session.predict(self.frames, features=_FEATURES)
        atomic_feature = result["atomic_feature"]
        structural_feature = result["structural_feature"]
        output_layer = self.plain.atomic_model.fitting_net.nets[()].layers[-1]
        weight = output_layer.w.detach().cpu().numpy()
        bias = output_layer.b.detach().cpu().numpy()
        residual = atom_energy[0] - (atomic_feature[0] @ weight + bias)[:, 0]
        for itype in np.unique(self.atype):
            same = residual[self.atype == itype]
            np.testing.assert_allclose(same, same[0], rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(
            structural_feature, atomic_feature.sum(axis=1), rtol=1e-12
        )

    def test_bridged_model_takes_the_learned_child(self, tmp_path: Path) -> None:
        """A bridged composition reports the embeddings of its learned child.

        At and beyond its data edges the contact clamp of the learned child
        is the identity, so the child evaluates the plain model and the
        per-atom embeddings agree, and the atom type the composition excludes
        leaves the structural feature only.
        """
        params = normalize_model(_DPA4C_BRIDGED_CONFIG)
        model = build(copy.deepcopy(params)).eval()
        model.atomic_model.models[0].load_state_dict(
            self.plain.atomic_model.state_dict()
        )
        path = str(tmp_path / "bridged.pt")
        _save_pt_checkpoint(model, params, path)
        with (
            infer.open_session(self.plain_path) as direct,
            infer.open_session(path) as composite,
        ):
            plain = direct.predict(self.frames, features=_FEATURES)
            bridged = composite.predict(self.frames, features=_FEATURES)
        for name in ("descriptor", "atomic_feature"):
            np.testing.assert_allclose(
                bridged[name], plain[name], rtol=1e-12, atol=1e-12
            )
        counted = self.atype != 2
        np.testing.assert_array_equal(
            bridged.contributions("structural_feature")[0], counted
        )
        np.testing.assert_allclose(
            bridged["structural_feature"],
            plain["atomic_feature"][:, counted].sum(axis=1),
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.abs(plain["atomic_feature"][0, ~counted]).max() > 1e-3
