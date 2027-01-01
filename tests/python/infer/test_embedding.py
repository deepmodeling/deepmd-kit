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
from deepmd.execution.kernels.dpa4c import (
    graph_compress,
)
from deepmd.export.serialization import (
    export_model_record,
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
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
)
from ...cases.training.config import (
    normalize_model,
)
from .metadata import (
    canonical_evaluator,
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


_DPA4_CONDITIONS = {
    "fparam": _FPARAM,
    "aparam": _APARAM,
    "charge_spin": _CHARGE_SPIN,
    "mixed_type": True,
}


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
    model_params = normalize_model(_DPA4_CONFIG)
    model = get_model(copy.deepcopy(model_params)).to(torch.float64)
    _perturb(model, seed=3)
    model.eval()
    checkpoint_path = str(tmp_path / "dpa4.pt")
    _save_pt_checkpoint(model, copy.deepcopy(model_params), checkpoint_path)
    data = {"model": model.serialize()}
    pte_path = str(tmp_path / "dpa4.pte")
    export_model_record(pte_path, copy.deepcopy(data))
    with DeepPot(checkpoint_path) as checkpoint:
        reference = checkpoint.eval_embedding(
            _COORDS, _CELLS, _ATYPES, dtype="fp64", **_DPA4_CONDITIONS
        )
    for value in reference:
        value.setflags(write=False)
    return {
        "torch": checkpoint_path,
        "pte": pte_path,
        "data": data,
        "reference": reference,
    }


def test_dpa4_embedding_exclusions_padding_and_dtype(dpa4_models: dict) -> None:
    """Graph embeddings respect exclusions, virtual-atom padding, and default dtype."""
    with DeepPot(dpa4_models["torch"]) as checkpoint:
        descriptor, atomic_feature, structural_feature = dpa4_models["reference"]
        for evaluate, expected in (
            (checkpoint.eval_descriptor, descriptor),
            (checkpoint.eval_fitting_last_layer, atomic_feature),
        ):
            actual = evaluate(
                _COORDS, _CELLS, _ATYPES, dtype="fp64", **_DPA4_CONDITIONS
            )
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
                _COORDS, _CELLS, _ATYPES, **_DPA4_CONDITIONS
            )
        )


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
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "1")
    config = copy.deepcopy(_DPA4C_CONFIG)
    config["descriptor"].update(channels=8, precision="float32")
    config["fitting_net"].update(
        precision="float32", numb_fparam=1, numb_aparam=dim_aparam
    )
    model = get_model(normalize_model(config)).eval()
    descriptor_model = model.get_descriptor()
    descriptor_model.enable_compression(1.4, table_stride_1=0.01)
    nframes = 2
    with (
        DeepPot(model, auto_batch_size=split) as dp,
        mock.patch.object(
            torch.ops.deepmd,
            "dpa4c_graph_compress",
            wraps=torch.ops.deepmd.dpa4c_graph_compress,
        ) as kernel,
    ):
        descriptor, atomic_feature, structural_feature = dp.eval_embedding(
            np.empty((nframes, 0, 3)),
            _CELLS if periodic else None,
            np.empty(0, dtype=np.int32),
            fparam=_FPARAM,
            aparam=np.empty((nframes, 0, dim_aparam)) if dim_aparam else None,
            dtype="fp64",
        )
    assert kernel.call_count == (nframes if split else 1)
    assert descriptor.shape == (nframes, 0, descriptor_model.get_dim_out())
    dim_hidden = config["fitting_net"]["neuron"][-1]
    assert atomic_feature.shape == (nframes, 0, dim_hidden)
    assert structural_feature.shape == (nframes, dim_hidden)
    assert all(
        output.dtype == np.float64
        for output in (descriptor, atomic_feature, structural_feature)
    )
    np.testing.assert_array_equal(structural_feature, 0.0)


def test_dpa4_frozen_and_direct_graph_embeddings(
    dpa4_models: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen model and the direct graph reproduce the checkpoint embeddings.

    The frozen model evaluates one frame per batch, so its frame and atomic
    parameters are split along with the frames.
    """
    expected = dpa4_models["reference"]
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(_ATYPES.shape[1]))
    with (
        DeepPot(dpa4_models["pte"]) as evaluator,
        mock.patch.object(
            evaluator.session,
            "embedding_graph",
            wraps=evaluator.session.embedding_graph,
        ) as evaluate,
    ):
        frozen = evaluator.eval_embedding(
            _COORDS, _CELLS, _ATYPES, dtype="fp64", **_DPA4_CONDITIONS
        )
    assert evaluate.call_count == 2
    _assert_embeddings_close(frozen, expected, rtol=1e-12, atol=1e-12)

    model = deserialize_export_model(dpa4_models["data"]).cpu().eval()
    types = torch.from_numpy(_ATYPES)
    graph = build_neighbor_graph(
        torch.from_numpy(_COORDS),
        types,
        torch.from_numpy(_CELLS),
        model.get_rcut(),
        canonicalize=True,
    )
    with torch.no_grad():
        ret = model.atomic_model.forward_common_embedding_graph(
            graph,
            types.reshape(-1),
            fparam=torch.from_numpy(_FPARAM),
            aparam=torch.from_numpy(_APARAM).reshape(-1, 1),
            charge_spin=torch.from_numpy(_CHARGE_SPIN),
        )
    nframes, natoms = _ATYPES.shape
    direct = (
        ret["descriptor"].reshape(nframes, natoms, -1),
        ret["atomic_feature"].reshape(nframes, natoms, -1),
        ret["structural_feature"],
    )
    _assert_embeddings_close(direct, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.usefixtures("isolated_logging")
def test_feature_files_preserve_inputs(dpa4_models: dict, tmp_path: Path) -> None:
    """HDF5 group paths and descriptor targets retain the original files."""
    container = tmp_path / "sample.h5"
    with h5py.File(container, "w") as stream:
        stream["water/type.raw"] = [0, 1]
    manifest = tmp_path / "systems.txt"
    manifest.write_text(f"{container}#/water\n")
    options = ["-m", dpa4_models["torch"], "-f", str(manifest)]
    with pytest.raises(ValueError, match="conflicts with input"):
        main(["embed", *options, "-o", str(container)])
    with h5py.File(container, "r") as stream:
        np.testing.assert_array_equal(stream["water/type.raw"], [0, 1])
    target = tmp_path / "water.npy"
    target.hardlink_to(manifest)
    with pytest.raises(ValueError, match="conflicts with input"):
        main(["eval-desc", *options, "-o", str(tmp_path)])
    assert manifest.read_text() == f"{container}#/water\n"


@pytest.mark.usefixtures("isolated_logging")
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
    export_model_record(path, record, with_comm=False)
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
    params = normalize_model(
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
    export_model_record(path, snapshot, with_comm=False)
    assert serialize_from_file(path)["supports_embedding"] is True
    for source in (snapshot, path):
        restored = InferenceSession(source)
        assert restored.metadata["lower_input_kind"] == "graph"
        assert restored.metadata["bounded_neighbors"]
        _assert_embeddings_close(
            restored.eval_embedding(*args, dtype="native"), expected
        )

    model.get_descriptor().select_ranked_neighbors()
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
    model = get_model(copy.deepcopy(model_params)).to(torch.float64)
    _perturb(model, seed=3)
    path = str(tmp_path / "model.pt")
    _save_pt_checkpoint(model.eval(), copy.deepcopy(model_params), path)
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
    def _models(self, tmp_path: Path) -> None:
        params = normalize_model(_DPA4C_CONFIG)
        self.plain = get_model(copy.deepcopy(params)).eval()
        _perturb(self.plain, seed=11)
        self.plain_path = str(tmp_path / "plain.pt")
        _save_pt_checkpoint(self.plain, params, self.plain_path)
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
            mock.patch.dict(os.environ, DP_CUDA_INFER="1"),
            mock.patch(
                "deepmd.execution.heads.ener_fitting.fused_fitting_available",
                return_value=True,
            ),
            mock.patch(
                "deepmd.execution.heads.ener_fitting.fitting_layout",
                side_effect=AssertionError("Embedding must skip fused fitting"),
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

    def test_bridged_model_takes_the_learned_child(self, tmp_path: Path) -> None:
        """A bridged composition reports the embeddings of its learned child.

        At and beyond its data edges the contact clamp of the learned child
        is the identity, so the child evaluates the plain model and the
        per-atom embeddings agree, and the atom type the composition excludes
        leaves the structural feature only.
        """
        params = normalize_model(_DPA4C_BRIDGED_CONFIG)
        model = get_model(copy.deepcopy(params)).eval()
        model.atomic_model.models[0].load_state_dict(
            self.plain.atomic_model.state_dict()
        )
        path = str(tmp_path / "bridged.pt")
        _save_pt_checkpoint(model, params, path)
        args = self.coord, self.cell, self.atype
        with DeepPot(self.plain_path) as direct, DeepPot(path) as composite:
            plain = direct.eval_embedding(*args, dtype="fp64")
            bridged = composite.eval_embedding(*args, dtype="fp64")
        np.testing.assert_allclose(bridged[0], plain[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bridged[1], plain[1], rtol=1e-12, atol=1e-12)
        counted = self.atype != 2
        np.testing.assert_allclose(
            bridged[2], plain[1][:, counted].sum(axis=1), rtol=1e-12, atol=1e-12
        )
        assert np.abs(plain[1][0, ~counted]).max() > 1e-3


def test_multiblock_canonical_metadata_keeps_the_embedding_graph_generic(
    tmp_path: "os.PathLike[str]",
) -> None:
    """The archive's energy ABI does not change the embedding graph layout."""
    config = copy.deepcopy(_DPA4C_CONFIG)
    config["descriptor"].update(n_blocks=2, precision="float32")
    config["fitting_net"]["precision"] = "float32"
    model_params = normalize_model(config)
    model = get_model(copy.deepcopy(model_params)).eval()
    _perturb(model, seed=5)
    from deepmd.execution.contract import (
        CanonicalRoute,
        CanonicalStatus,
    )
    from deepmd.execution.kernels.dpa4c import (
        canonical,
    )

    path = os.path.join(tmp_path, "model.pt")
    _save_pt_checkpoint(model, copy.deepcopy(model_params), path)
    route = CanonicalRoute(
        status=CanonicalStatus.SELECTED,
        engine=canonical,
        requires_source_csr=False,
        requires_reciprocal=True,
    )
    args = _COORDS[:1], _CELLS[:1], _ATYPES[0]
    with (
        DeepPot(path, device="cpu", neighbor_graph_method="dense") as direct,
        canonical_evaluator(model, model_params, route, method="dense") as frozen,
    ):
        assert frozen.session.graph.inputs.canonical
        assert frozen.metadata["has_message_passing"]
        for evaluator in (direct, frozen):
            features = evaluator.session.feature_model("eval_embedding")
            features.get_descriptor().enable_compression(0.5)
        expected = direct.eval_embedding(*args)
        search = frozen.session.graph.inputs.search
        with mock.patch.object(search, "full_graph", wraps=search.full_graph) as build:
            actual = frozen.eval_embedding(*args)
        assert build.call_args.kwargs["canonical"] is False
        frozen.session.graph.runner.assert_not_called()
    _assert_embeddings_close(actual, expected, rtol=1e-6, atol=1e-6)
