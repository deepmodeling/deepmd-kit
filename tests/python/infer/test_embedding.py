# SPDX-License-Identifier: LGPL-3.0-or-later
"""Embedding extraction of the PyTorch implementation (``DeepPot.eval_embedding``).

The embeddings are the per-atom descriptor, the per-atom activation after the
last fitting hidden layer (atomic feature) and its masked atom-sum over every
frame (structural feature), evaluated by one forward on the neighbor graph.
"""

import copy
import os
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import h5py
import numpy as np
import pytest
import torch

from deepmd.cli.main import (
    main,
)
from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.dpmodel.model.base_model import BaseModel as DPBaseModel
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    deserialize_export_model,
    serialize_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.kernels.dpa4c import (
    graph_compress,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)

from ...cases.paths import (
    REFERENCE,
)

# A small fp64 DPA4 conditioned on the frame charge state, with a frame and an
# atomic parameter and an excluded atom type, so that every conditioning input
# and the exclusion convention of the structural feature are exercised. The
# charge state and the frame parameter have defaults.
_DPA4_CONFIG = {
    "type": "dpa4",
    "type_map": ["O", "H"],
    "atom_exclude_types": [1],
    "descriptor": {
        "type": "dpa4",
        "sel": 1,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "precision": "float64",
        "seed": 1,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "numb_fparam": 1,
        "default_fparam": [0.1],
        "numb_aparam": 1,
        "precision": "float64",
        "seed": 1,
    },
}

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

# Two frames of a water-like box. The second frame pads its last slot with a
# virtual atom (type -1), as a batch of unequal atom counts does.
_ATYPES = np.array([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, -1]], dtype=np.int32)
_COORDS = np.array(
    [
        [
            [1.0, 1.0, 1.0],
            [3.2, 1.4, 1.1],
            [1.3, 1.8, 1.0],
            [0.4, 1.2, 1.6],
            [3.6, 2.0, 1.3],
            [3.4, 0.7, 1.7],
        ],
        [
            [1.1, 0.9, 1.0],
            [3.0, 1.5, 1.2],
            [1.4, 1.7, 0.9],
            [0.5, 1.1, 1.7],
            [3.7, 2.1, 1.2],
            [0.0, 0.0, 0.0],
        ],
    ]
)
_CELLS = np.tile((np.eye(3) * 6.0).reshape(1, 9), (2, 1))
_FPARAM = np.array([[0.3], [-0.7]])
_APARAM = np.linspace(-0.5, 0.6, _ATYPES.size).reshape(*_ATYPES.shape, 1)
# One charge state per frame, neither of them the default of the model.
_CHARGE_SPIN = np.array([[1.0, 2.0], [-1.0, 2.0]])


def _normalize_model(model: dict) -> dict:
    config = {
        "model": copy.deepcopy(model),
        "training": {"training_data": {"systems": ["dummy"]}, "numb_steps": 1},
        "loss": {"type": "ener"},
        "learning_rate": {"type": "exp", "start_lr": 1e-3},
    }
    return normalize(update_deepmd_input(config, warning=False))["model"]


def _perturb(model: torch.nn.Module, seed: int, scale: float = 0.05) -> None:
    """Move every weight off its initialization, zero-initialized ones included.

    The noise has standard deviation ``scale``, small enough to keep the
    activations of order one.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point():
                noise = torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
                parameter.add_(scale * noise.to(parameter.device))


def _save_checkpoint(model: torch.nn.Module, model_params: dict, path: str) -> str:
    """Write a PyTorch training checkpoint."""
    wrapper = ModelState(model, model_params=copy.deepcopy(model_params))
    torch.save({"model": wrapper.state_dict()}, path)
    return path


def _assert_embeddings_close(
    actual: tuple[np.ndarray, ...], expected: tuple[np.ndarray, ...], **tol: float
) -> None:
    for name, aa, ee in zip(
        ("descriptor", "atomic_feature", "structural_feature"),
        actual,
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(aa, ee, err_msg=name, **tol)


@pytest.fixture(scope="module")
def dpa4_models(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One DPA4 model saved as a PyTorch checkpoint and a frozen ``.pte``."""
    tmp_path = tmp_path_factory.mktemp("dpa4_embedding")
    model_params = _normalize_model(_DPA4_CONFIG)
    model = get_model(copy.deepcopy(model_params)).to(torch.float64)
    _perturb(model, seed=3)
    model.eval()
    checkpoint_path = _save_checkpoint(model, model_params, str(tmp_path / "dpa4.pt"))
    data = {"model": model.serialize()}
    pte_path = str(tmp_path / "dpa4.pte")
    deserialize_to_file(pte_path, copy.deepcopy(data))
    return {"torch": checkpoint_path, "pte": pte_path, "data": data}


def test_dpa4_embedding_exclusions_padding_and_dtype(dpa4_models: dict) -> None:
    """Graph embeddings respect exclusions, virtual-atom padding, and default dtype."""
    kwargs = {
        "fparam": _FPARAM,
        "aparam": _APARAM,
        "charge_spin": _CHARGE_SPIN,
        "mixed_type": True,
        "dtype": "fp64",
    }
    checkpoint = DeepPot(dpa4_models["torch"])
    descriptor, atomic_feature, structural_feature = checkpoint.eval_embedding(
        _COORDS, _CELLS, _ATYPES, **kwargs
    )
    for evaluate, expected in (
        (checkpoint.eval_descriptor, descriptor),
        (checkpoint.eval_fitting_last_layer, atomic_feature),
    ):
        actual = evaluate(_COORDS, _CELLS, _ATYPES, **kwargs)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.abs(atomic_feature[0, _ATYPES[0] == 1]).max() > 1e-3
    np.testing.assert_allclose(
        structural_feature, atomic_feature[:, :2].sum(axis=1), rtol=1e-12
    )
    assert not descriptor[1, -1].any() and not atomic_feature[1, -1].any()
    # The default output precision is float32.
    assert all(
        out.dtype == np.float32
        for out in checkpoint.eval_embedding(
            _COORDS,
            _CELLS,
            _ATYPES,
            fparam=_FPARAM,
            aparam=_APARAM,
            charge_spin=_CHARGE_SPIN,
            mixed_type=True,
        )
    )


@pytest.mark.skipif(
    not graph_compress.op_available(),
    reason="the compressed DPA4C operator is not built",
)
@pytest.mark.parametrize(
    ("dim_aparam", "periodic", "auto_batch_size"),
    [(0, False, False), (0, True, 1), (1, True, False), (1, False, 1)],
)
def test_compressed_empty_frames(
    dim_aparam: int,
    auto_batch_size: bool | int,
    periodic: bool,
    tmp_path: "os.PathLike[str]",
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty-node-capable descriptor retains feature widths and zero totals.

    Exercise empty atomic parameters and per-frame parameters too, including
    when automatic batching evaluates one empty frame at a time.
    """
    config = copy.deepcopy(_DPA4C_CONFIG)
    config["descriptor"]["precision"] = "float32"
    config["fitting_net"].update(
        precision="float32", numb_fparam=1, numb_aparam=dim_aparam
    )
    model_params = _normalize_model(config)
    model = get_model(copy.deepcopy(model_params)).eval()
    path = _save_checkpoint(model, model_params, os.path.join(tmp_path, "empty.pt"))
    dp = DeepPot(path, auto_batch_size=auto_batch_size)
    # Embeddings evaluate the deserialized model. Its compressed operator
    # supports empty nodes, unlike the uncompressed descriptor graph forward.
    descriptor_model = dp.session.feature_model(
        "eval_embedding"
    ).atomic_model.descriptor
    descriptor_model.enable_compression(1.4, table_stride_1=0.01)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    nframes = 2
    descriptor, atomic_feature, structural_feature = dp.eval_embedding(
        np.empty((nframes, 0, 3)),
        _CELLS if periodic else None,
        np.empty(0, dtype=np.int32),
        fparam=_FPARAM,
        aparam=np.empty((nframes, 0, dim_aparam)) if dim_aparam else None,
        dtype="fp64",
    )
    assert descriptor.shape == (nframes, 0, descriptor_model.get_dim_out())
    dim_hidden = config["fitting_net"]["neuron"][-1]
    assert atomic_feature.shape == (nframes, 0, dim_hidden)
    assert structural_feature.shape == (nframes, dim_hidden)
    assert all(
        output.dtype == np.float64
        for output in (descriptor, atomic_feature, structural_feature)
    )
    np.testing.assert_array_equal(structural_feature, 0.0)


def test_dpa4_frozen_model_and_dpmodel(dpa4_models: dict) -> None:
    """A frozen model and the NumPy dpmodel give the embeddings of the checkpoint.

    The frozen model evaluates one frame per batch, so its frame and atomic
    parameters are split along with the frames.
    """
    kwargs = {
        "fparam": _FPARAM,
        "aparam": _APARAM,
        "charge_spin": _CHARGE_SPIN,
        "mixed_type": True,
        "dtype": "fp64",
    }
    expected = DeepPot(dpa4_models["torch"]).eval_embedding(
        _COORDS, _CELLS, _ATYPES, **kwargs
    )
    frozen = DeepPot(
        dpa4_models["pte"], auto_batch_size=_ATYPES.shape[1]
    ).eval_embedding(_COORDS, _CELLS, _ATYPES, **kwargs)
    _assert_embeddings_close(frozen, expected, rtol=1e-12, atol=1e-12)

    # The dpmodel atomic model takes the same graph in NumPy.
    model = DPBaseModel.deserialize(copy.deepcopy(dpa4_models["data"]["model"]))
    graph = build_neighbor_graph(
        _COORDS, _ATYPES, _CELLS, model.get_rcut(), canonicalize=True
    )
    ret = model.atomic_model.forward_common_embedding_graph(
        graph,
        _ATYPES.reshape(-1),
        fparam=_FPARAM,
        aparam=_APARAM.reshape(-1, 1),
        charge_spin=_CHARGE_SPIN,
    )
    nframes, natoms = _ATYPES.shape
    numpy_embeddings = (
        ret["descriptor"].reshape(nframes, natoms, -1),
        ret["atomic_feature"].reshape(nframes, natoms, -1),
        ret["structural_feature"],
    )
    _assert_embeddings_close(numpy_embeddings, expected, rtol=1e-10, atol=1e-12)


def test_dpa4_command_reads_the_conditions_of_the_system(
    dpa4_models: dict, tmp_path: Path
) -> None:
    """Embedding and descriptor commands use each system's own conditions.

    Two mixed-type systems pad their second frame with a virtual atom. One
    stores the frame and atomic parameters and the charge state of every
    frame; the other stores the atomic parameters alone and so takes the
    default frame parameter and charge state of the model. For each, the
    command writes the embeddings that the Python interface returns for the
    same inputs, and the types of the virtual atoms.
    """
    nframes, natoms = _ATYPES.shape
    stored = {
        "conditioned": {"fparam": _FPARAM, "charge_spin": _CHARGE_SPIN},
        "defaults": {},
    }
    systems = tmp_path / "systems"
    for name, conditions in stored.items():
        system = systems / name / "sample"
        set_dir = system / "set.000"
        set_dir.mkdir(parents=True)
        np.savetxt(system / "type.raw", np.zeros(natoms, dtype=int), fmt="%d")
        (system / "type_map.raw").write_text("\n".join(_DPA4_CONFIG["type_map"]) + "\n")
        arrays = {
            "coord": _COORDS.reshape(nframes, -1),
            "box": _CELLS,
            "real_atom_types": _ATYPES,
            "aparam": _APARAM.reshape(nframes, -1),
            **conditions,
        }
        for key, value in arrays.items():
            np.save(set_dir / f"{key}.npy", value)
    output = tmp_path / "embedding.hdf5"
    path = dpa4_models["torch"]
    options = ["-m", path, "--dtype", "fp64"]
    with mock.patch.object(torch, "load", wraps=torch.load) as load:
        main(["embed", *options, "-s", str(systems), "-o", str(output)])
    load.assert_called_once()
    datafile = tmp_path / "systems.txt"
    datafile.write_text("".join(f"{systems / name / 'sample'}\n" for name in stored))
    main(["eval-desc", *options, "-f", str(datafile), "-o", str(tmp_path / "desc")])

    written = {}
    with DeepPot(path) as dp, h5py.File(output, "r") as stream:
        assert set(stream) == {"sample", "sample_1"}
        for group in stream.values():
            name = Path(group.attrs["system"]).parent.name
            np.testing.assert_array_equal(group["atom_types"][:], _ATYPES)
            written[name] = tuple(
                group[key][:]
                for key in ("descriptor", "atomic_feature", "structural_feature")
            )
            expected = dp.eval_embedding(
                _COORDS,
                _CELLS,
                _ATYPES,
                aparam=_APARAM,
                mixed_type=True,
                dtype="fp64",
                **stored[name],
            )
            _assert_embeddings_close(written[name], expected, rtol=1e-12, atol=1e-12)
            filename = "sample.npy" if name == "conditioned" else "sample_1.npy"
            np.testing.assert_allclose(
                np.load(tmp_path / "desc" / filename),
                expected[0],
                rtol=1e-12,
                atol=1e-12,
            )
    # The conditions the first system stores move its embeddings away from
    # those of the defaults.
    conditioned, defaults = written["conditioned"][1], written["defaults"][1]
    assert np.abs(conditioned - defaults).max() > 1e-2 * np.abs(defaults).max()


_SE_A_DESCRIPTOR = {
    "type": "se_e2_a",
    "sel": [1, 1],
    "rcut": 4.0,
    "rcut_smth": 0.5,
    "neuron": [4, 8],
    "axis_neuron": 4,
    "precision": "float64",
    "seed": 1,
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


def test_linear_embedding_provider(tmp_path: Path) -> None:
    """Only a learned term supplies features, even when a table comes first."""
    table = tmp_path / "pair.txt"
    np.savetxt(table, [[0, 1], [1, 0.5], [2, 0.25], [3, 0]])
    pair = {"type": "pairtab", "tab_file": str(table), "rcut": 3.0, "sel": 8}
    params = {"type": "linear_ener", "type_map": ["O"], "models": [pair]}
    model = get_model(params).eval()
    record = serialize_model(model, None)
    assert record["supports_embedding"] is False
    # A portable declaration cannot supply features missing from the model.
    record["supports_embedding"] = True
    path = str(tmp_path / "pair.pte")
    deserialize_to_file(path, record, with_comm=False)
    assert serialize_from_file(path)["supports_embedding"] is False
    args = (_COORDS[:1], None, np.zeros_like(_ATYPES[0]))
    with pytest.raises(NotImplementedError, match="eval_embedding"):
        InferenceSession(record).eval_embedding(*args)

    learned = {
        "descriptor": _DPA1_DESCRIPTOR,
        "fitting_net": {"neuron": [8], "seed": 1},
    }
    model = get_model({**params, "models": [pair, learned]}).eval()
    evaluator = DeepEval(model)
    assert evaluator.session.eager_record()["supports_embedding"] is True
    descriptor, hidden, total = evaluator.eval_embedding(*args, dtype="native")
    np.testing.assert_allclose(evaluator.eval_descriptor(*args), descriptor)
    np.testing.assert_allclose(evaluator.eval_fitting_last_layer(*args), hidden)
    np.testing.assert_allclose(total, hidden.sum(axis=1))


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
    model = get_model(params).eval()
    record = serialize_model(model, None)
    assert record["supports_embedding"] is False
    evaluator = InferenceSession(record)
    args = (_COORDS[:1], None, _ATYPES[0])
    assert evaluator.eval_embedding(*args, output="descriptor").shape == (1, 6, 8)
    with pytest.raises(NotImplementedError, match="eval_embedding"):
        evaluator.eval_embedding(*args)

    params["fitting_net"] = {"neuron": [], "seed": 1}
    model = get_model(params).eval()
    evaluator = InferenceSession(model)
    descriptor, hidden, _ = evaluator.eval_embedding(*args, dtype="native")
    np.testing.assert_allclose(hidden, descriptor)


def test_spin_embedding_record() -> None:
    """A spin-conditioned model cannot extract embeddings from geometry alone."""
    spin = {"scheme": "native", "use_spin": [True, False, False]}
    model = get_model({**_DPA4C_CONFIG, "spin": spin}).eval()
    assert serialize_model(model, None)["supports_embedding"] is False


@pytest.mark.parametrize(
    "descriptor", [_DPA1_DESCRIPTOR, _DPA2_DESCRIPTOR], ids=["dpa1", "dpa2"]
)
def test_bounded_embedding_round_trip(descriptor: dict, tmp_path: Path) -> None:
    """Selecting a finite neighborhood preserves the source model's features."""
    params = _normalize_model(
        {
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "fitting_net": {"neuron": [8], "seed": 1},
        }
    )
    model = get_model(copy.deepcopy(params)).eval()
    record = serialize_model(model, params)
    record["bounded_neighbors"] = True
    # Periodic images in the smaller cell exceed the selection limits.
    args = (_COORDS[:1] / 2, _CELLS[:1] / 2, _ATYPES[0])
    original = InferenceSession(record)
    expected = original.eval_embedding(*args, dtype="native")
    full = DeepEval(model).eval_descriptor(*args)
    assert not np.allclose(expected[0], full)
    snapshot = original.eager_record()
    assert snapshot["supports_embedding"] is True
    assert snapshot["lower_input_kind"] == "graph"
    assert snapshot["bounded_neighbors"]
    path = str(tmp_path / "bounded.pte")
    deserialize_to_file(path, snapshot, with_comm=False)
    assert serialize_from_file(path)["supports_embedding"] is True
    for source in (snapshot, path):
        restored = InferenceSession(source)
        assert restored.metadata["lower_input_kind"] == "graph"
        assert restored.metadata["bounded_neighbors"]
        _assert_embeddings_close(
            restored.eval_embedding(*args, dtype="native"), expected
        )

    model.get_descriptor().disable_graph_lower()
    disabled = DeepEval(serialize_model(model, params))
    _assert_embeddings_close(disabled.eval_embedding(*args, dtype="native"), expected)
    np.testing.assert_allclose(disabled.eval_descriptor(*args), expected[0])

    snapshot["supports_embedding"] = False
    for source in (snapshot, deserialize_export_model(snapshot).eval()):
        restricted = DeepEval(source)
        assert restricted.session.eager_record()["supports_embedding"] is False
        np.testing.assert_allclose(restricted.eval_descriptor(*args), expected[0])
        with pytest.raises(NotImplementedError, match="neighbor-graph"):
            restricted.eval_embedding(*args)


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
    model_params = _normalize_model(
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
    model = get_model(copy.deepcopy(model_params)).to(torch.float64)
    _perturb(model, seed=3)
    path = _save_checkpoint(model.eval(), model_params, str(tmp_path / "model.pt"))
    actual = DeepEval(path).eval_embedding(
        _COORDS, _CELLS, _ATYPES, mixed_type=True, dtype="fp64"
    )
    assert all(value.dtype == np.float64 for value in actual)
    real = _ATYPES >= 0
    np.testing.assert_array_equal(actual[0][~real], 0.0)
    np.testing.assert_array_equal(actual[1][~real], 0.0)
    with np.load(REFERENCE / "embedding_reference.npz") as reference:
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
    def _models(self, tmp_path: "os.PathLike[str]") -> None:
        self.plain_params = _normalize_model(_DPA4C_CONFIG)
        self.plain = get_model(copy.deepcopy(self.plain_params)).eval()
        _perturb(self.plain, seed=11)
        self.plain_path = _save_checkpoint(
            self.plain, self.plain_params, os.path.join(tmp_path, "plain.pt")
        )
        self.bridged_params = _normalize_model(_DPA4C_BRIDGED_CONFIG)
        bridged = get_model(copy.deepcopy(self.bridged_params)).eval()
        bridged.atomic_model.models[0].load_state_dict(
            self.plain.atomic_model.state_dict()
        )
        self.bridged_path = _save_checkpoint(
            bridged, self.bridged_params, os.path.join(tmp_path, "bridged.pt")
        )
        # A jittered cubic lattice holding every type, whose pairs all lie
        # beyond the data edges of the contact clamp.
        grid = np.stack(np.meshgrid(*(np.arange(2),) * 3, indexing="ij"), axis=-1)
        jitter = np.random.default_rng(1).uniform(-0.3, 0.3, (8, 3))
        self.coord = ((grid.reshape(8, 3) + 0.5) * 3.0 + jitter).reshape(1, 8, 3)
        self.atype = np.array([0, 2, 1, 1, 0, 2, 1, 0], dtype=np.int32)
        self.cell = _CELLS[:1]

    def test_atomic_feature_reproduces_the_atomic_energy(self) -> None:
        """The output layer maps the atomic feature to the atomic energy.

        The fitting output of an atom is its output layer applied to the
        atomic feature plus a per-type bias, so the residual of the atomic
        energy depends on the atom type alone. The fused fitting operator is
        made available, since an embedding forward keeps the reference
        network wherever that operator would serve the energy.
        """
        dp = DeepPot(self.plain_path)
        _, _, _, atom_energy, _ = dp.eval(
            self.coord, self.cell, self.atype, atomic=True
        )
        with (
            mock.patch(
                "deepmd.execution.heads.ener_fitting.fused_fitting_available",
                return_value=True,
            ),
            mock.patch(
                "deepmd.execution.heads.ener_fitting.fitting_eligible",
                return_value=True,
            ),
        ):
            _, atomic_feature, structural_feature = dp.eval_embedding(
                self.coord, self.cell, self.atype, dtype="fp64"
            )
        output_layer = self.plain.atomic_model.fitting_net.nets[()].layers[-1]
        weight = output_layer.w.detach().cpu().numpy()
        bias = output_layer.b.detach().cpu().numpy()
        residual = atom_energy[0, :, 0] - (atomic_feature[0] @ weight + bias)[:, 0]
        for itype in np.unique(self.atype):
            same = residual[self.atype == itype]
            np.testing.assert_allclose(same, same[0], rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(
            structural_feature, atomic_feature.sum(axis=1), rtol=1e-12
        )

    def test_bridged_model_takes_the_learned_child(self) -> None:
        """A bridged composition reports the embeddings of its learned child.

        At and beyond its data edges the contact clamp of the learned child
        is the identity, so the child evaluates the plain model and the
        per-atom embeddings agree, and the atom type the composition excludes
        leaves the structural feature only.
        """
        plain = DeepPot(self.plain_path).eval_embedding(
            self.coord, self.cell, self.atype, dtype="fp64"
        )
        bridged = DeepPot(self.bridged_path).eval_embedding(
            self.coord, self.cell, self.atype, dtype="fp64"
        )
        np.testing.assert_allclose(bridged[0], plain[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bridged[1], plain[1], rtol=1e-12, atol=1e-12)
        counted = self.atype != 2
        np.testing.assert_allclose(
            bridged[2], plain[1][:, counted].sum(axis=1), rtol=1e-12, atol=1e-12
        )
        assert np.abs(plain[1][0, ~counted]).max() > 1e-3


def _charge_model():
    config = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float32",
            "seed": 11,
            "add_chg_spin_ebd": True,
            "default_chg_spin": [0.0, 1.0],
        },
        "fitting_net": {
            "neuron": [16, 16],
            "precision": "float32",
            "seed": 11,
            "resnet_dt": False,
            "activation_function": "silu",
        },
    }
    model_params = _normalize_model(config)
    model = get_model(copy.deepcopy(model_params)).eval()
    # The charge-state head starts with a zero projection, which would make
    # the two states indistinguishable; this opening separates them far beyond
    # the compression error.
    _perturb(model.atomic_model.descriptor.charge_spin_embedding, seed=5, scale=0.3)
    return model, model_params


def test_portable_charge_route_and_constants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    from deepmd.execution.kernels.dpa4c import (
        canonical,
    )
    from deepmd.execution.programs.contract import (
        CanonicalStatus,
        resolve_canonical_lower,
    )
    from deepmd.export.snapshot import (
        prepare_model,
        resolve_export,
    )
    from deepmd.export.tracing import (
        trace_lower,
    )

    model, _ = _charge_model()
    model.atomic_model.descriptor.enable_compression(1.4, table_stride_1=0.01)
    frozen_path = os.path.join(tmp_path, "compressed.pt2")
    data = {"model": model.serialize()}
    with monkeypatch.context() as patch:
        for available in (True, False):
            patch.setattr(
                canonical, "op_available", lambda available=available: available
            )
            route = resolve_canonical_lower(model, device=nvidia_target)
            assert route.evaluator == ("dpa4c" if available else None)
            if not available:
                assert route.status is CanonicalStatus.FALLBACK
                assert route.reason is not None
                assert "dpa4c_canonical_compress_energy_force" in route.reason
            snapshot = resolve_export(frozen_path, data, "auto", device=nvidia_target)
            assert snapshot.lower_kind == ("dpa_canonical" if available else "graph")
    monkeypatch.setattr(canonical, "op_available", lambda: False)
    monkeypatch.setattr(graph_compress, "op_available", lambda *args: False)
    monkeypatch.setattr(graph_compress, "ef_op_available", lambda *args: False)
    graph = resolve_export(frozen_path, data, "graph")
    with graph.kernel_policy():
        prepared = prepare_model(graph, do_atomic_virial=True, with_comm=False)
        lower = trace_lower(prepared)
    assert prepared.charge_state is not None
    assert prepared.charge_state.fold.descriptor is graph.model.get_descriptor()
    assert any(lower.metadata["charge_state_constants"])


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="AOTInductor compile is slow (minutes); run locally only by default.",
)
@pytest.mark.parametrize(
    ("portable", "lower"), [(False, "auto"), (True, "auto"), (False, "graph")]
)
def test_compressed_charge_state(
    tmp_path: "os.PathLike[str]",
    monkeypatch: pytest.MonkeyPatch,
    portable: bool,
    lower: str,
) -> None:
    """A compressed archive serves every charge state to its embeddings.

    Compression folds the default charge state into the tables of the
    descriptor, which a runtime state rebuilds. The fused descriptor of the
    frozen archive reads those tables, and its embeddings follow the
    uncompressed checkpoint at both states, within the compression error,
    which the separation of the two states exceeds.
    """
    from deepmd.execution.kernels.dpa4c import (
        canonical,
    )

    monkeypatch.setenv("DP_CUDA_INFER", "1")
    if portable:
        monkeypatch.setattr(canonical, "op_available", lambda: False)
        monkeypatch.setattr(graph_compress, "op_available", lambda *args: False)
        monkeypatch.setattr(graph_compress, "ef_op_available", lambda *args: False)
    elif canonical.backend_device_type() != "cuda" or not graph_compress.op_available():
        pytest.skip("requires CUDA and the compressed DPA4C operator")
    model, model_params = _charge_model()
    reference = DeepPot(
        _save_checkpoint(model, model_params, os.path.join(tmp_path, "ref.pt"))
    )
    model.atomic_model.descriptor.enable_compression(1.4, table_stride_1=0.01)
    frozen_path = os.path.join(tmp_path, "compressed.pt2")
    data = {"model": model.serialize()}
    deserialize_to_file(frozen_path, data, lower_kind=lower)
    frozen = DeepPot(frozen_path)

    atype = np.array([0, 0, 1, 1, 1, 1], dtype=np.int32)
    states = {"default": np.array([[0.0, 1.0]]), "other": np.array([[1.0, 2.0]])}
    expected = {
        name: reference.eval_embedding(
            _COORDS[:1], _CELLS[:1], atype, charge_spin=charge_spin, dtype="fp64"
        )
        for name, charge_spin in states.items()
    }
    # The fused operators serve an inference call on every device at this
    # level.
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with mock.patch.object(
        graph_compress,
        "dpa4c_graph_compress",
        wraps=graph_compress.dpa4c_graph_compress,
    ) as kernel:
        for name, charge_spin in states.items():
            actual = frozen.eval_embedding(
                _COORDS[:1], _CELLS[:1], atype, charge_spin=charge_spin, dtype="fp64"
            )
            _assert_embeddings_close(actual, expected[name], rtol=1e-4, atol=1e-5)
    assert kernel.call_count == len(states)
    # The exported energy/force lower must read the updated tables too.
    for state in (states["default"], states["other"], states["default"]):
        args = (_COORDS[:1], _CELLS[:1], atype)
        for actual_value, reference_value in zip(
            frozen.eval(*args, charge_spin=state),
            reference.eval(*args, charge_spin=state),
            strict=True,
        ):
            np.testing.assert_allclose(
                actual_value, reference_value, rtol=1e-4, atol=1e-5
            )
    # The whole call shares one folded state even when batching splits frames.
    for batch_size in (None, AutoBatchSize(initial_batch_size=len(atype))):
        monkeypatch.setattr(frozen.session, "auto_batch_size", batch_size)
        with pytest.raises(ValueError, match="single state"):
            frozen.eval_embedding(
                np.tile(_COORDS[:1], (2, 1, 1)),
                np.tile(_CELLS[:1], (2, 1)),
                atype,
                charge_spin=np.concatenate(list(states.values())),
            )
    assert (
        np.abs(expected["other"][1] - expected["default"][1]).max()
        > 1e-2 * np.abs(expected["default"][1]).max()
    )


def test_multiblock_canonical_metadata_keeps_the_embedding_graph_generic(
    tmp_path: "os.PathLike[str]",
) -> None:
    """The archive's energy ABI does not change the embedding graph layout."""
    config = copy.deepcopy(_DPA4C_CONFIG)
    config["descriptor"].update(n_blocks=2, precision="float32")
    config["fitting_net"]["precision"] = "float32"
    model_params = _normalize_model(config)
    model = get_model(copy.deepcopy(model_params)).eval()
    _perturb(model, seed=5)
    dp = DeepPot(
        _save_checkpoint(model, model_params, os.path.join(tmp_path, "model.pt"))
    )
    dp.session.feature_model("eval_embedding").get_descriptor().enable_compression(0.5)
    expected = dp.eval_embedding(_COORDS[:1], _CELLS[:1], _ATYPES[0])
    # Canonical archive metadata is sufficient to exercise the CPU embedding
    # path: no compiled energy/force entry point is called by this API.
    dp.metadata.update(lower_input_kind="dpa_canonical", has_message_passing=True)
    actual = dp.eval_embedding(_COORDS[:1], _CELLS[:1], _ATYPES[0])
    # The fp32 graph reductions need not be bitwise repeatable on CUDA.
    _assert_embeddings_close(actual, expected, rtol=1e-6, atol=1e-6)
