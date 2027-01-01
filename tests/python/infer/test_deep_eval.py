# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for PyTorch inference via the DeepPot / InferenceSession interface.

Verifies the full pipeline:
    model.serialize() → export_model_record(.pte) → DeepPot(.pte) → eval()
"""

import json
import os
import sys
import tempfile
import unittest
import zipfile
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
)
from deepmd.execution.kernels.dpa4c import (
    canonical,
    graph_compress,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    is_nv_available,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.serialization import (
    export_model_record,
    serialize_from_file,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.session import (
    loader,
)
from deepmd.infer.session.charge_state import (
    single_charge_state,
)

from ...cases.models.dpa3 import (
    deployment_config,
)
from ...cases.seed import (
    GLOBAL_SEED,
)
from ..support.energy import (
    _assert_energy_outputs,
)
from .metadata import (
    check_metadata_only,
    strip_extra,
)


@dataclass(frozen=True)
class EnergyArchive:
    path: Path
    model: EnergyModel
    width: int


def _introspection_model(
    descriptor_type: str, *, numb_fparam: int = 0, numb_aparam: int = 0
) -> EnergyModel:
    if descriptor_type == "se_e2_a":
        descriptor = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    else:
        from deepmd.execution.descriptors.dpa1 import (
            DescrptDPA1,
        )

        descriptor = DescrptDPA1(4.0, 0.5, [8, 6], ntypes=2, seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        mixed_types=descriptor.mixed_types(),
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
        seed=GLOBAL_SEED,
    )
    return EnergyModel(descriptor, fitting, type_map=["foo", "bar"]).double().eval()


def _introspection_archive(directory: Path, descriptor: str) -> EnergyArchive:
    model = _introspection_model(descriptor)
    path = directory / "model.pte"
    export_model_record(
        str(path), {"model": model.serialize(), "bounded_neighbors": True}
    )
    return EnergyArchive(path, model, model.get_descriptor().get_dim_out())


@pytest.fixture(scope="module")
def sea(tmp_path_factory: pytest.TempPathFactory) -> EnergyArchive:
    return _introspection_archive(tmp_path_factory.mktemp("sea"), "se_e2_a")


@pytest.fixture(scope="module")
def dpa1(tmp_path_factory: pytest.TempPathFactory) -> EnergyArchive:
    return _introspection_archive(tmp_path_factory.mktemp("dpa1"), "dpa1")


@pytest.fixture(scope="module")
def compiled_sea(sea: EnergyArchive, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("compiled") / "model.pt2"
    export_model_record(
        str(path), {"model": sea.model.serialize()}, do_atomic_virial=True
    )
    return path


def _five_atoms(seed: int = GLOBAL_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.random.default_rng(seed).random((1, 5, 3)) * 8.0
    cells = np.eye(3).reshape(1, 9) * 10.0
    types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    return coords, cells, types


def _introspection_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.random.default_rng(42).random((1, 6, 3))
    cells = 5.0 * np.eye(3).reshape(1, 3, 3)
    atom_types = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    return coords, cells, atom_types


def _assert_repeatable(a: np.ndarray, b: np.ndarray) -> None:
    """Two evals of the same inputs must agree.

    CPU reductions are bit-exact. CUDA reductions may vary in the last
    few bits of their float64 results.
    """
    if DEVICE.type == "cpu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)


class TestChargeStateBoundary(unittest.TestCase):
    """Validate each embedding row before dispatch to a compiled kernel."""

    WIDTH = 2

    def test_folded_path_rejects_unaddressable_states(self) -> None:
        with self.assertRaisesRegex(ValueError, r"multiplicity must lie in \[0, 100\)"):
            single_charge_state([1, 100], self.WIDTH)

    def test_an_unaddressable_state_is_rejected_in_any_frame(self) -> None:
        # The check covers every frame, not just the first.
        with self.assertRaisesRegex(ValueError, "charge must be an integer"):
            validate_charge_states([[1.0, 2.0], [0.5, 2.0]], nframes=2)

    def test_addressable_states_pass_through_unchanged(self) -> None:
        np.testing.assert_array_equal(
            validate_charge_states([[-3, 4], [0, 1]], nframes=2),
            [[-3.0, 4.0], [0.0, 1.0]],
        )
        self.assertEqual(
            single_charge_state([[2, 1], [2, 1]], self.WIDTH, nframes=2), (2.0, 1.0)
        )

    def test_shape_contracts_are_kept(self) -> None:
        with self.assertRaisesRegex(ValueError, "complete .* pairs"):
            validate_charge_states([1.0])
        with self.assertRaisesRegex(ValueError, "one charge state per frame"):
            validate_charge_states([[1, 2]], nframes=2)
        with self.assertRaisesRegex(ValueError, "same charge_spin pair"):
            single_charge_state([[1, 2], [3, 4]], self.WIDTH, nframes=2)


def _check_bounded_inference(
    model: EnergyModel, dp: DeepPot, other: DeepPot | None = None
) -> None:
    """Match the eager model for different box, frame and atom counts."""
    rng = np.random.default_rng(GLOBAL_SEED)
    for nframes, natoms, periodic in ((1, 5, True), (3, 4, True), (1, 3, False)):
        coords = rng.random((nframes, natoms, 3)) * (8.0 if periodic else 5.0)
        types = np.arange(natoms, dtype=np.int32) % 2
        cells = (
            np.tile(10 * np.eye(3).reshape(1, 9), (nframes, 1)) if periodic else None
        )
        ref = model(
            torch.as_tensor(coords, device=DEVICE).requires_grad_(),
            torch.as_tensor(
                np.tile(types, (nframes, 1)), dtype=torch.long, device=DEVICE
            ),
            None if cells is None else torch.as_tensor(cells, device=DEVICE),
            do_atomic_virial=periodic,
        )
        output = dp.eval(coords, cells, types, atomic=periodic)
        _assert_energy_outputs(output, ref, atomic=periodic)
        if other is not None:
            other_output = other.eval(coords, cells, types, atomic=periodic)
            for left, right in zip(output, other_output, strict=True):
                np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10)


def test_model_api(sea: EnergyArchive) -> None:
    with DeepPot(sea.path) as dp:
        evaluator = dp.session
        assert evaluator.metadata["lower_input_kind"] == "graph"
        assert evaluator.metadata["bounded_neighbors"]
        assert evaluator.metadata["graph_selection_limit"] == 14
        assert isinstance(evaluator.get_model(), torch.nn.Module)
        assert evaluator.output_kind == "ener"
        assert evaluator.get_model_def_script() == {}
        assert evaluator.get_rcut() == 4.0
        assert evaluator.get_ntypes() == 2
        assert evaluator.get_type_map() == ["foo", "bar"]
        assert evaluator.get_dim_fparam() == 0
        assert evaluator.get_dim_aparam() == 0
        assert evaluator.get_sel_type() == sea.model.get_sel_type()
        assert not dp.has_spin
        assert dp.use_spin == []


def test_serialize_returns_model_tree(sea: EnergyArchive, tmp_path: Path) -> None:
    """Inspection and removal of the archive leave its portable weights intact."""
    path = tmp_path / "model.pte"
    os.link(sea.path, path)
    expected = serialize_from_file(str(sea.path))["model"]
    np.testing.assert_equal(expected, sea.model.serialize())
    with DeepPot(path) as dp:
        path.unlink()
        np.testing.assert_equal(dp.serialize(), expected)
        dp.get_model_size()
        np.testing.assert_equal(dp.serialize(), expected)


def test_pte_load_is_independent_of_default_device(sea: EnergyArchive) -> None:
    """Archive loading and inference retain the recorded tensor devices."""
    args = _five_atoms()
    with DeepPot(sea.path) as loaded:
        expected = loaded.eval(*args, atomic=True)
    for default_device in ("meta", "cuda:9999999"):
        with torch.device(default_device), DeepPot(sea.path) as dp:
            data = serialize_from_file(str(sea.path))
            actual = dp.eval(*args, atomic=True)
        np.testing.assert_equal(data["model"], sea.model.serialize())
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)


def test_eval_consistency(sea: EnergyArchive) -> None:
    with DeepPot(sea.path) as dp:
        _check_bounded_inference(sea.model, dp)


def test_output_capabilities_and_atomic_shorthand(
    sea: EnergyArchive, tmp_path: Path
) -> None:
    """Validate expanded request fields against actual session capabilities."""
    from deepmd.dpmodel.serialization import (
        deserialize_model,
        load_dp_model,
        save_dp_model,
    )

    coords, cells, types = _five_atoms()
    ref = sea.model(
        torch.as_tensor(coords, device=DEVICE).requires_grad_(),
        torch.as_tensor(types[None], dtype=torch.long, device=DEVICE),
        torch.as_tensor(cells, device=DEVICE),
        do_atomic_virial=True,
    )

    no_av_path = tmp_path / "no_atomic_virial.pte"
    export_model_record(
        str(no_av_path),
        {"model": sea.model.serialize(), "bounded_neighbors": True},
        do_atomic_virial=False,
    )
    with DeepPot(no_av_path) as dp:
        assert dp.available_outputs == frozenset(
            {"atom_energy", "energy", "force", "virial", "mask"}
        )
        dp.require_outputs(("energy", "atom_energy", "force", "virial"))
        with mock.patch.object(
            dp.session.graph, "evaluate", wraps=dp.session.graph.evaluate
        ) as evaluate:
            for call in (
                lambda: dp.require_outputs("atom_virial"),
                lambda: dp.predict(coords, cells, types, output="atom_virial"),
                lambda: dp.predict(coords, cells, types, atomic=True),
                lambda: dp.eval(coords, cells, types, atomic=True),
            ):
                with pytest.raises(NotImplementedError, match="without atomic virials"):
                    call()
            evaluate.assert_not_called()

        atom_only = dp.predict(coords, cells, types, output="atom_energy")
        assert set(atom_only) == {"atom_energy"}
        np.testing.assert_allclose(
            atom_only["atom_energy"],
            ref["atom_energy"].detach().cpu().numpy(),
            rtol=1e-10,
            atol=1e-10,
        )
        both = dp.predict(coords, cells, types, output=("energy", "atom_energy"))
        assert set(both) == {"energy", "atom_energy"}
        np.testing.assert_allclose(
            both["energy"],
            ref["energy"].detach().cpu().numpy(),
            rtol=1e-10,
            atol=1e-10,
        )
        _assert_energy_outputs(dp.eval(coords, cells, types), ref, atomic=False)

    portable_path = tmp_path / "portable.dp"
    save_dp_model(str(portable_path), {"model": sea.model.serialize()})
    for source in (portable_path, deserialize_model(load_dp_model(str(portable_path)))):
        with DeepPot(source) as dp:
            assert dp.available_outputs == frozenset({"atom_energy", "energy", "mask"})
            dp.require_outputs(("energy", "atom_energy"))
            with mock.patch.object(
                dp.session, "_eval_model", wraps=dp.session._eval_model
            ) as evaluate:
                for call in (
                    lambda: dp.require_outputs(("energy", "force", "virial")),
                    lambda: dp.predict(coords, cells, types, output="force"),
                    lambda: dp.predict(coords, cells, types, output="virial"),
                    lambda: dp.predict(coords, cells, types, output="atom_virial"),
                    lambda: dp.predict(
                        coords, cells, types, output=("energy", "force")
                    ),
                ):
                    with pytest.raises(NotImplementedError, match="NumPy reference"):
                        call()
                evaluate.assert_not_called()

            named = dp.predict(coords, cells, types, output=("energy", "atom_energy"))
            for key in ("energy", "atom_energy"):
                np.testing.assert_allclose(
                    named[key],
                    ref[key].detach().cpu().numpy(),
                    rtol=1e-10,
                    atol=1e-10,
                )
            # Legacy shorthand retains documented NaN placeholders for derivatives.
            energy, force, virial, atom_energy, atom_virial = dp.eval(
                coords, cells, types, atomic=True
            )
            np.testing.assert_allclose(
                energy, ref["energy"].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                atom_energy,
                ref["atom_energy"].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
            )
            assert np.isnan(force).all()
            assert np.isnan(virial).all()
            assert np.isnan(atom_virial).all()

    with DeepPot(sea.model) as live:
        assert {
            "energy",
            "atom_energy",
            "force",
            "virial",
            "atom_virial",
            "hessian",
        } <= (live.available_outputs)
        with mock.patch.object(
            torch.autograd, "grad", wraps=torch.autograd.grad
        ) as grad:
            atom_only = live.predict(coords, cells, types, output="atom_energy")
        grad.assert_not_called()
        np.testing.assert_allclose(
            atom_only["atom_energy"],
            ref["atom_energy"].detach().cpu().numpy(),
            rtol=1e-10,
            atol=1e-10,
        )
        _assert_energy_outputs(
            live.eval(coords, cells, types, atomic=True), ref, atomic=True
        )


def test_dynamic_shapes(sea: EnergyArchive) -> None:
    """The nearest atom can follow more than sum(sel) other candidates."""
    record = serialize_from_file(str(sea.path))["model"]
    restored = EnergyModel.deserialize(record).double().to(DEVICE).eval()
    width = sea.model.get_nsel()
    coords = np.random.default_rng(GLOBAL_SEED).uniform(0.7, 2.0, (1, width + 2, 3))
    coords[0, 0] = 0.0
    coords[0, -1] = [0.5, 0.0, 0.0]
    types = np.arange(width + 2, dtype=np.int32) % 2
    energies = {}
    with DeepPot(sea.path) as dp:
        for size in (2, width + 1, width + 2):
            x, t = coords[:, :size], types[:size]
            output = dp.eval(x, None, t, atomic=True)
            for model in (sea.model, restored):
                reference = model(
                    torch.as_tensor(x, device=DEVICE),
                    torch.as_tensor(t[None], dtype=torch.long, device=DEVICE),
                    do_atomic_virial=True,
                )
                _assert_energy_outputs(output, reference)
            energies[size] = output[3][0, 0]
    assert not np.allclose(
        energies[width + 2], energies[width + 1], rtol=1e-10, atol=1e-10
    )


def test_metadata_only_pte(
    sea: EnergyArchive, tmp_path: Path, deterministic_reductions: None
) -> None:
    """Inference requires program metadata but not the portable weights."""
    stripped = tmp_path / "stripped.pte"
    strip_extra(sea.path, stripped)
    check_metadata_only(sea.path, stripped, sea.model, _five_atoms(GLOBAL_SEED + 29))
    broken = tmp_path / "no_metadata.pte"
    strip_extra(sea.path, broken, "metadata.json")
    with pytest.raises(ValueError, match=r"missing 'metadata\.json'"):
        DeepPot(broken)


def test_metadata_only_pt2(
    compiled_sea: Path,
    sea: EnergyArchive,
    tmp_path: Path,
    deterministic_reductions: None,
) -> None:
    """Compiled deployment records occupy the model/extra directory."""
    stripped = tmp_path / "stripped.pt2"
    strip_extra(compiled_sea, stripped)
    with zipfile.ZipFile(compiled_sea) as archive:
        names = archive.namelist()
        assert "model/extra/metadata.json" in names
        assert "model/extra/model_def_script.json" in names
        assert "model/extra/model.json" in names
        assert "model/extra/output_keys.json" not in names
        assert "model/extra/model_params.json" not in names
    check_metadata_only(
        compiled_sea, stripped, sea.model, _five_atoms(GLOBAL_SEED + 29)
    )


def test_pt2_output_order(compiled_sea: Path, tmp_path: Path) -> None:
    """A program cannot bind a reordered list of physical outputs."""
    path = tmp_path / "reordered.pt2"
    with zipfile.ZipFile(compiled_sea) as source, zipfile.ZipFile(path, "w") as target:
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename == "model/extra/metadata.json":
                metadata = json.loads(data)
                metadata["output_keys"].reverse()
                data = json.dumps(metadata).encode()
            target.writestr(entry, data)
    with pytest.raises(ValueError, match="output_keys"):
        DeepPot(path)


def test_pt2_vs_pte_consistency(
    compiled_sea: Path, sea: EnergyArchive, tmp_path: Path
) -> None:
    """Removing the published path during loading leaves the selected graph intact."""
    path = tmp_path / "model.pt2"
    os.link(compiled_sea, path)
    load = loader.load_package

    def unpublish(*args: Any, **kwargs: Any) -> object:
        path.unlink()
        return load(*args, **kwargs)

    with (
        mock.patch.object(loader, "load_package", unpublish),
        DeepPot(path) as compiled,
        DeepPot(sea.path) as exported,
    ):
        assert not path.exists()
        np.testing.assert_equal(compiled.serialize(), sea.model.serialize())
        _check_bounded_inference(sea.model, compiled, exported)


@pytest.mark.skipif(DEVICE.type != "cuda", reason="Requires a CUDA inference device")
def test_cpu_package_on_cuda(sea: EnergyArchive, tmp_path: Path) -> None:
    """A package compiled for the CPU retains its device on a CUDA host."""
    path = tmp_path / "cpu.pt2"
    with mock.patch("deepmd.execution.runtime.env.DEVICE", torch.device("cpu")):
        export_model_record(
            str(path), {"model": sea.model.serialize()}, do_atomic_virial=True
        )
    args = _five_atoms()
    with DeepPot(path) as dp, DeepPot(sea.path) as reference:
        assert dp.session.device.type == "cpu"
        assert reference.session.device.type == "cuda"
        actual = dp.eval(*args, atomic=True)
        expected = reference.eval(*args, atomic=True)
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            dp.eval_descriptor(*args),
            reference.eval_descriptor(*args),
            rtol=1e-10,
            atol=1e-10,
        )


def test_bounded_conditioned_inference(tmp_path: Path) -> None:
    """Both formats use a default frame parameter and required atom parameters."""
    ds = DescrptSeA(4.0, 0.5, [8, 6], seed=GLOBAL_SEED)
    fitting = EnergyFittingNet(
        2,
        ds.get_dim_out(),
        mixed_types=ds.mixed_types(),
        numb_fparam=1,
        default_fparam=[1.0],
        numb_aparam=2,
        seed=GLOBAL_SEED,
    )
    # The loaded state can supply a different default from the construction input.
    state = fitting.state_dict()
    state["default_fparam_tensor"] = fitting.default_fparam_tensor.new_full((1,), 0.5)
    fitting.load_state_dict(state)
    assert fitting.get_default_fparam() == [0.5]
    model = EnergyModel(ds, fitting, type_map=["foo", "bar"]).double().eval()
    coords, cells, types = _five_atoms()
    ap = np.random.default_rng(GLOBAL_SEED).random(10)
    ref = model(
        torch.as_tensor(coords, device=DEVICE).requires_grad_(),
        torch.as_tensor(types[None], dtype=torch.long, device=DEVICE),
        torch.as_tensor(cells, device=DEVICE),
        fparam=torch.tensor([[0.5]], dtype=torch.float64, device=DEVICE),
        aparam=torch.as_tensor(ap.reshape(1, 5, 2), device=DEVICE),
        do_atomic_virial=True,
    )
    for suffix in (".pte", ".pt2"):
        path = str(tmp_path / f"conditioned{suffix}")
        export_model_record(path, {"model": model.serialize()}, do_atomic_virial=True)
        with DeepPot(path) as dp:
            assert dp.get_dim_fparam() == 1
            assert dp.get_dim_aparam() == 2
            assert dp.has_default_fparam()
            with pytest.raises(ValueError, match="aparam"):
                dp.eval(coords, cells, types)
            actual = dp.eval(coords, cells, types, aparam=ap, atomic=True)
            explicit = dp.eval(coords, cells, types, aparam=ap, fparam=[0.5])
            _assert_energy_outputs(actual, ref, atomic=True)
            for value, default in zip(explicit, actual[:3], strict=True):
                np.testing.assert_allclose(value, default, rtol=1e-10, atol=1e-10)
            for kwargs in ({"aparam": ap + 0.5}, {"aparam": ap, "fparam": [1.0]}):
                changed = dp.eval(coords, cells, types, **kwargs)
                assert not np.allclose(changed[0], actual[0])


def _check_type_table(dp: DeepPot, model: EnergyModel) -> None:
    """The type table includes its zero padding row."""
    expected = model.get_descriptor().type_embedding().detach().cpu().numpy()
    assert expected.shape[0] == model.get_ntypes() + 1
    np.testing.assert_array_equal(expected[-1], 0.0)
    actual = dp.eval_typeebd()
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_typeebd_dpa1(dpa1: EnergyArchive) -> None:
    with DeepPot(dpa1.path) as dp:
        _check_type_table(dp, dpa1.model)


def test_typeebd_uses_the_composition_element_order() -> None:
    """Each descriptor contributes only its element rows and final padding."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    left, right = deployment_config(), deployment_config()
    left["descriptor"]["add_chg_spin_ebd"] = True
    right["type_map"] = ["H", "O", "C"]
    model = get_model(
        {"type": "linear_ener", "type_map": ["O", "H"], "models": [left, right]}
    )
    first, second = (
        child.descriptor.type_embedding().detach().cpu().numpy()
        for child in model.atomic_model.models
    )
    with DeepPot(model) as dp:
        np.testing.assert_allclose(
            dp.eval_typeebd(), np.concatenate((first, second[[1, 0, -1]]), axis=1)
        )


def test_typeebd_sea_raises(sea: EnergyArchive) -> None:
    with DeepPot(sea.path) as dp, pytest.raises(KeyError):
        dp.eval_typeebd()


def test_features_match_exported_atomic_energy(
    sea: EnergyArchive, dpa1: EnergyArchive
) -> None:
    """A cell with more neighbors than slots tests the exported selection."""
    coords, cells, atom_types = _introspection_inputs()
    args = (coords, cells * 0.5, atom_types)
    for archive in (sea, dpa1):
        with DeepPot(archive.path) as dp:
            assert dp.metadata["lower_input_kind"] == "graph"
            assert dp.metadata["bounded_neighbors"]
            descriptor, atomic, structural = dp.eval_embedding(*args, dtype="native")
            assert descriptor.shape == (1, 6, archive.width)
            np.testing.assert_allclose(descriptor, dp.eval_descriptor(*args))
            np.testing.assert_allclose(atomic, dp.eval_fitting_last_layer(*args))
            np.testing.assert_allclose(structural, atomic.sum(axis=1), atol=1e-12)
            restored = dp.session.feature_model("eval_embedding")
            assert restored.get_dp_atomic_model() is restored.atomic_model
            # SE-A fits each type separately. DPA1 shares a single network.
            fitting = archive.model.atomic_model.fitting_net
            energy = dp.eval(*args, atomic=True)[3]
            for itype in range(dp.get_ntypes()):
                key = () if fitting.mixed_types else (itype,)
                layer = fitting.nets[key].layers[-1]
                weight = layer.w.detach().cpu().numpy()
                bias = layer.b.detach().cpu().numpy()
                mask = atom_types == itype
                projected = atomic[:, mask] @ weight + bias
                np.testing.assert_allclose(
                    projected, energy[:, mask], rtol=1e-10, atol=1e-10
                )


def test_feature_inputs_and_repeatability(
    sea: EnergyArchive, dpa1: EnergyArchive
) -> None:
    """Array and sequence inputs produce the same atomic features."""
    args = _introspection_inputs()
    lists = tuple(value.tolist() for value in args)
    for archive in (sea, dpa1):
        with DeepPot(archive.path) as dp:
            for evaluate, size in (
                (dp.eval_descriptor, archive.width),
                (dp.eval_fitting_last_layer, 120),
            ):
                values = evaluate(*args)
                assert values.shape == (1, 6, size)
                _assert_repeatable(values, evaluate(*lists))


def test_features_require_conditioning() -> None:
    args = _introspection_inputs()
    for dim in (0, 2):
        model = _introspection_model("se_e2_a", numb_fparam=1, numb_aparam=dim)
        with DeepPot(model) as dp:
            evaluate = dp.eval_fitting_last_layer if dim else dp.eval_descriptor
            width = 120 if dim else model.get_descriptor().get_dim_out()
            params = {"aparam": np.zeros((1, 6, dim))} if dim else {}
            with pytest.raises(ValueError, match="fparam is required"):
                evaluate(*args, **params)
            values = evaluate(*args, fparam=np.array([0.5]), **params)
            assert values.shape == (1, 6, width)


@pytest.fixture(scope="module")
def spin_model() -> torch.nn.Module:
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    return get_model(
        {
            "type_map": ["foo", "bar"],
            "descriptor": {
                "type": "dpa1",
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "sel": 14,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {"seed": GLOBAL_SEED},
            "spin": {"use_spin": [True, False], "virtual_scale": [0.5, 0.0]},
        }
    )


def test_eval_typeebd_spin(spin_model: torch.nn.Module) -> None:
    with DeepPot(spin_model) as dp:
        _check_type_table(dp, spin_model.backbone_model)


@pytest.mark.parametrize(
    "method", ["eval_descriptor", "eval_fitting_last_layer", "eval_embedding"]
)
def test_spin_features_require_a_spin_free_model(
    spin_model: torch.nn.Module, method: str
) -> None:
    with (
        DeepPot(spin_model) as dp,
        pytest.raises(NotImplementedError, match="spin models"),
    ):
        getattr(dp, method)(*_introspection_inputs())


def test_nlist_backend_selection(sea: EnergyArchive) -> None:
    from deepmd.infer.graph import (
        neighbors,
    )

    with mock.patch.object(
        neighbors, "make_neighbor_list", wraps=neighbors.make_neighbor_list
    ) as build:
        with (
            DeepPot(sea.path) as default,
            DeepPot(sea.path, nlist_backend="native") as native,
        ):
            assert [call.args[0] for call in build.call_args_list] == ["auto", "native"]
            args = _five_atoms()
            for value, reference in zip(
                default.eval(*args), native.eval(*args), strict=True
            ):
                np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="Unknown nlist_backend"):
        DeepPot(sea.path, nlist_backend="bogus")


def test_requested_backend_unavailable_raises(sea: EnergyArchive) -> None:
    with (
        mock.patch.dict(sys.modules, {"vesin_torch": None}),
        pytest.raises(ImportError, match=r"cpu requires vesin\[torch\]") as failure,
    ):
        DeepPot(sea.path, nlist_backend="vesin", device="cpu")
    assert isinstance(failure.value.__cause__, ModuleNotFoundError)
    with (
        mock.patch(
            "deepmd.execution.neighbor.ranked.require_nv_available",
            side_effect=ImportError("nvalchemi-toolkit-ops is not installed."),
        ),
        pytest.raises(ImportError, match="nvalchemi-toolkit-ops"),
    ):
        DeepPot(sea.path, nlist_backend="nv")


@pytest.mark.parametrize(
    "backend, frames, periodic",
    [
        ("ase", 1, True),
        ("ase", 3, True),
        ("vesin", 1, True),
        ("vesin", 1, False),
        ("nv", 3, True),
    ],
)
def test_bounded_search_matches_native(
    sea: EnergyArchive, backend: str, frames: int, periodic: bool
) -> None:
    if backend == "ase":
        ase = pytest.importorskip("ase.neighborlist")
        options = {
            "neighbor_list": ase.NewPrimitiveNeighborList(cutoffs=4.0, bothways=True)
        }
    else:
        available = is_vesin_torch_available if backend == "vesin" else is_nv_available
        if not available(DEVICE):
            pytest.skip(f"{backend} search is unavailable on {DEVICE}")
        options = {"nlist_backend": backend}

    natoms = 5 if backend == "ase" else 6
    rng = np.random.default_rng(GLOBAL_SEED + 21)
    coords = rng.random((frames, natoms, 3)) * 8.0
    cells = np.tile(np.eye(3).reshape(1, 9) * 10.0, (frames, 1)) if periodic else None
    types = np.arange(natoms, dtype=np.int32) % 2
    args = coords, cells, types
    tol = 1e-9 if backend == "nv" else 1e-10
    with (
        DeepPot(sea.path, nlist_backend="native", auto_batch_size=False) as native,
        DeepPot(sea.path, auto_batch_size=False, **options) as other,
    ):
        atomic = not (backend == "ase" and frames > 1)
        actual = other.eval(*args, atomic=atomic)
        expected = native.eval(*args, atomic=atomic)
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=tol, atol=tol)
        for method in ("eval_descriptor", "eval_fitting_last_layer"):
            value = getattr(other, method)(*args)
            reference = getattr(native, method)(*args)
            assert value.shape == reference.shape
            np.testing.assert_allclose(
                value, reference, rtol=tol, atol=tol, err_msg=method
            )


def test_bounded_tie_across_batch_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child uses the first two images from its unsaturated parent row.

    A four-atom budget splits three identical frames into two and one.
    Both searches must choose the same self-image at the child's limit.
    """
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    monkeypatch.delenv("DP_INFER_BATCH_SIZE", raising=False)
    hybrid_cfg = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "hybrid",
            "list": [
                {
                    "type": "se_atten",
                    "sel": 8,
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "neuron": [4, 8],
                    "axis_neuron": 4,
                    "attn": 8,
                    "attn_layer": 0,
                    "seed": 1,
                },
                {
                    "type": "se_atten",
                    "sel": 2,
                    "rcut_smth": 0.5,
                    "rcut": 3.0,
                    "neuron": [4, 8],
                    "axis_neuron": 4,
                    "attn": 8,
                    "attn_layer": 0,
                    "seed": 2,
                },
            ],
        },
        "fitting_net": {"neuron": [8, 8], "seed": 1},
    }
    hybrid = get_model(hybrid_cfg).double().eval()
    x2 = np.tile([[0.0, 0.0, 0.0], [0.25, 1.25, 0.0]], (3, 1, 1))
    b2 = np.tile(np.diag([2.0, 7.0, 7.0]).reshape(1, 9), (3, 1))
    with (
        DeepPot(
            hybrid, nlist_backend="native", auto_batch_size=False, device="cpu"
        ) as native_dp,
        DeepPot(
            hybrid, nlist_backend="auto", auto_batch_size=4, device="cpu"
        ) as auto_dp,
    ):
        for actual, expected in zip(
            auto_dp.eval(x2, b2, [0, 1]), native_dp.eval(x2, b2, [0, 1]), strict=True
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_nv_embedding_at_a_distance_tie() -> None:
    """A single retained neighbor must agree for features and energies."""
    from itertools import (
        permutations,
    )

    from deepmd.execution.descriptors.dpa1 import (
        DescrptDPA1,
    )

    if not is_nv_available(DEVICE):
        pytest.skip(f"NV search is unavailable on {DEVICE}")
    descriptor = DescrptDPA1(
        1.0,
        0.3,
        1,
        ntypes=2,
        neuron=[4, 8],
        axis_neuron=2,
        attn_layer=0,
        seed=GLOBAL_SEED,
    )
    descriptor.select_ranked_neighbors()
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        neuron=[8, 8],
        mixed_types=True,
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(descriptor, fitting, type_map=["O", "H"]).double().eval()
    evaluator = DeepPot(
        model,
        auto_batch_size=False,
        nlist_backend="nv",
    )
    # Axis permutations are equidistant in exact arithmetic. A change
    # in the reduction order can change the species of the nearest atom.
    v = np.random.default_rng(GLOBAL_SEED).uniform(0.19, 0.28, (128, 3))
    coords = np.stack(
        [np.zeros_like(v), *(v[:, cols] for cols in permutations(range(3)))], axis=1
    )
    types = np.array([0, 0, 1, 0, 1, 1, 0])
    atomic = evaluator.eval_fitting_last_layer(coords, None, types)
    energy = evaluator.predict(coords, None, types, atomic=True)["atom_energy"]
    final = fitting.nets[()].layers[-1]
    projection = (
        atomic @ final.w.detach().cpu().numpy() + final.b.detach().cpu().numpy()
    )
    np.testing.assert_allclose(
        projection, energy.reshape(projection.shape), rtol=1e-10, atol=1e-10
    )


def _check_charge_ranges(path: Path) -> None:
    """Both explicit inputs and table rebuilds need a range for each column."""
    name = "model/extra/metadata.json"
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read(name))
    broken = path.with_name("invalid-ranges.pt2")
    ranges = metadata.pop("chg_spin_table_ranges")
    assert ranges == [[-100, 100], [0, 100]]
    for invalid in (
        None,
        ranges[:1],
        [[-100.0, 100], [0, 100]],
        [[-100, 100], [0, 101]],
    ):
        if invalid is not None:
            metadata["chg_spin_table_ranges"] = invalid
        with zipfile.ZipFile(broken, "w") as archive:
            archive.writestr(name, json.dumps(metadata))
        with pytest.raises(ValueError, match="chg_spin_table_ranges"):
            DeepPot(broken)


class TestDeepEvalEnerChgSpinPt2(unittest.TestCase):
    """Test .pt2 inference with charge_spin (DPA3 with add_chg_spin_ebd=True)."""

    @classmethod
    def setUpClass(cls) -> None:
        import copy

        from deepmd.config.factory import get_model as dp_get_model

        cls.default_chg_spin = [-1.0, 2.0]

        config = deployment_config()
        config["descriptor"].update(
            add_chg_spin_ebd=True,
            default_chg_spin=cls.default_chg_spin,
            seed=GLOBAL_SEED,
        )
        config["fitting_net"]["seed"] = GLOBAL_SEED
        model = dp_get_model(copy.deepcopy(config))
        cls.model_data = {
            "model": model.serialize(),
            "model_def_script": config,
        }
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = str(Path(directory.name) / "model.pt2")
        export_model_record(cls.path, cls.model_data, do_atomic_virial=True)
        cls.dp = DeepPot(cls.path)
        cls.addClassCleanup(cls.dp.close)

    def test_charge_spin_takes_effect(self) -> None:
        """Each frame uses its own charge and multiplicity."""
        self.assertEqual(self.dp.session.get_dim_chg_spin(), 2)
        coords, cells, atom_types = _five_atoms()
        model = EnergyModel.deserialize(self.model_data["model"]).to(DEVICE).eval()
        states = np.array([[0.0, 0.0], [1.0, 2.0], [0.0, 3.0]])
        coords = coords.repeat(len(states), axis=0)
        cells = cells.repeat(len(states), axis=0)
        with self.assertRaisesRegex(ValueError, "charge_spin"):
            self.dp.eval(coords, cells, atom_types, charge_spin=states.T)
        reference = model(
            torch.as_tensor(coords, device=DEVICE),
            torch.as_tensor(
                np.tile(atom_types, (len(states), 1)), dtype=torch.long, device=DEVICE
            ),
            torch.as_tensor(cells, device=DEVICE),
            charge_spin=torch.as_tensor(states, device=DEVICE),
            do_atomic_virial=True,
        )
        first, second = reference["energy"][:2]
        self.assertFalse(torch.allclose(first, second))
        _check_type_table(self.dp, model)
        with (
            mock.patch.dict(os.environ, DP_INFER_BATCH_SIZE=str(len(atom_types))),
            DeepPot(self.path) as split,
            mock.patch.object(
                split.session, "_eval_model", wraps=split.session._eval_model
            ) as evaluate,
        ):
            actual = split.eval(
                coords, cells, atom_types, charge_spin=states.ravel(), atomic=True
            )
            self.assertEqual(
                [len(call.args[0]) for call in evaluate.call_args_list], [1, 1, 1]
            )
            _assert_energy_outputs(actual, reference, atomic=True)
        actual = self.dp.eval(
            coords, cells, atom_types, charge_spin=states, atomic=True
        )
        _assert_energy_outputs(actual, reference, atomic=True)

    def test_unaddressable_states_are_rejected(self) -> None:
        _check_charge_ranges(Path(self.path))
        with self.assertRaisesRegex(ValueError, "multiplicity must be an integer"):
            self.dp.eval(*_five_atoms(), charge_spin=[[0.0, 1.5]])

    def test_default_matches_explicit_default(self) -> None:
        args = _five_atoms()
        implicit = self.dp.eval(*args)
        explicit = self.dp.eval(*args, charge_spin=np.array([self.default_chg_spin]))
        for actual, expected in zip(implicit, explicit, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-10)


def _charge_state_model(resnet_dt: bool) -> torch.nn.Module:
    """Build a DPA4C model with nonzero electronic conditioning weights."""
    from deepmd.execution.bindings.factory import get_model as torch_get_model

    model = torch_get_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "precision": "float32",
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {
                "neuron": [8, 8],
                "precision": "float32",
                "resnet_dt": resnet_dt,
                "seed": 1,
            },
        }
    ).to(DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)
    with torch.no_grad():
        for param in model.get_descriptor().charge_spin_embedding.parameters():
            param.normal_(std=0.3, generator=generator)
    return model


def test_direct_charge_spin() -> None:
    """An explicit frame axis and discrete values survive the input cast."""
    model = _charge_state_model(resnet_dt=False).eval()
    coords, _, types = _five_atoms()
    coord = torch.as_tensor(coords, dtype=torch.float32, device=DEVICE).repeat(3, 1, 1)
    atype = torch.as_tensor(types, dtype=torch.long, device=DEVICE).repeat(3, 1)
    states = torch.tensor([[-100, 0], [99, 99], [0, 1]], device=DEVICE)
    expected = model(coord, atype, charge_spin=states)["energy"]
    actual = model(coord, atype, charge_spin=states.flatten())["energy"]
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="charge_spin"):
        model(coord, atype, charge_spin=states.T)
    for pair in ([1 + 1e-9, 1], [-101, 1], [0, -1], [False, True], [1j, 2]):
        state = torch.as_tensor(np.array(pair), device=DEVICE)
        with pytest.raises(ValueError, match="multiplicity"):
            model(coord, atype, charge_spin=state)


def _charge_outputs(
    dp: DeepPot, inputs: tuple[np.ndarray, ...], state: list[float]
) -> dict[str, np.ndarray]:
    predictions = dp.predict(*inputs, charge_spin=state)
    descriptor, fitting, structural = dp.eval_embedding(
        *inputs, charge_spin=state, dtype="fp64"
    )
    return {
        **predictions,
        "descriptor": descriptor,
        "fitting": fitting,
        "structural": structural,
    }


def _check_folded_batches(path: Path, inputs: tuple[np.ndarray, ...]) -> None:
    """A folded state is shared by all sub-batches of one request."""
    coords, cells, types = inputs
    batch = coords.repeat(2, axis=0), cells.repeat(2, axis=0), types
    state = np.array([[1.0, 2.0]])
    with (
        mock.patch.dict(os.environ, DP_INFER_BATCH_SIZE=str(len(types))),
        DeepPot(path, neighbor_graph_method="dense") as dp,
    ):
        for evaluate in (dp.eval, dp.eval_embedding):
            with pytest.raises(ValueError, match="same charge_spin pair"):
                evaluate(*batch, charge_spin=[[0, 1], [1, 2]])
            with pytest.raises(ValueError, match="or 2 pairs"):
                evaluate(*batch, charge_spin=state.repeat(3, axis=0))
            actual = evaluate(*batch, charge_spin=state)
            with pytest.raises(ValueError, match="charge_spin"):
                evaluate(*batch, charge_spin=state.T)
            expected = evaluate(*inputs, charge_spin=state)
            for value, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(value, reference.repeat(2, axis=0))


def _check_canonical_charge_inputs(
    path: Path,
    inputs: tuple[np.ndarray, ...],
    state: list[float],
    model: torch.nn.Module,
) -> None:
    """The dense and direct compact searches agree with the uncompressed network."""
    from deepmd.execution.neighbor import (
        canonical_graph,
    )

    coords, cells, types = inputs
    reference = model(
        torch.as_tensor(coords, device=DEVICE),
        torch.as_tensor(types[None], dtype=torch.int64, device=DEVICE),
        torch.as_tensor(cells, device=DEVICE),
        charge_spin=torch.as_tensor([state], dtype=torch.float64, device=DEVICE),
    )
    assert reference["force"].abs().max() > 1e-8
    for method, available in (
        ("dense", True),
        ("nv", is_nv_available(DEVICE)),
        ("vesin", is_vesin_torch_available(DEVICE)),
    ):
        if not available:
            continue
        with (
            DeepPot(path, auto_batch_size=False, neighbor_graph_method=method) as dp,
            mock.patch.object(
                canonical_graph,
                "canonical_graph_from_neighbor_graph",
                wraps=canonical_graph.canonical_graph_from_neighbor_graph,
            ) as convert,
        ):
            actual = dp.eval(*inputs, charge_spin=state)
        assert convert.call_count == (1 if method == "dense" else 0)
        for value, key in zip(actual[:3], ("energy", "force", "virial"), strict=True):
            np.testing.assert_allclose(
                value, reference[key].detach().cpu().numpy(), rtol=1e-4, atol=1e-5
            )


@pytest.mark.parametrize("route", ["portable", "graph", "dpa_canonical"])
def test_compressed_charge_state(
    route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switch the compiled program and feature tables against the original weights."""
    from deepmd.evaluation.compare import (
        evaluate_dataset,
    )

    monkeypatch.setenv("DP_CUDA_INFER", "1")
    if route == "portable":
        monkeypatch.setattr(graph_compress, "op_available", lambda *args: False)
        monkeypatch.setattr(graph_compress, "ef_op_available", lambda *args: False)
    elif not graph_compress.op_available():
        pytest.skip("The compressed DPA4C operator is required")
    elif route == "dpa_canonical" and (
        DEVICE.type != "cuda" or not canonical.op_available()
    ):
        pytest.skip("The compact CUDA operator is required")

    default, other = [0.0, 1.0], [2.0, 3.0]
    # The nearest pair is 2.70 Å apart, inside the 4 Å cutoff for every weight seed.
    inputs = _five_atoms(seed=42)
    model = _charge_state_model(resnet_dt=route == "graph")
    with DeepPot(model) as source:
        uncompressed = source.get_model()
        baseline = _charge_outputs(source, inputs, default)
        changed = _charge_outputs(source, inputs, other)
    assert np.max(np.abs(changed["force"])) > 1e-8
    for name in ("energy", "descriptor", "fitting"):
        assert np.max(np.abs(baseline[name] - changed[name])) > 1e-6, name
    assert np.max(np.abs(baseline["energy"] - changed["energy"])) > 1e-4
    assert np.max(np.abs(baseline["fitting"] - changed["fitting"])) > (
        1e-2 * np.abs(baseline["fitting"]).max()
    )

    model.get_descriptor().enable_compression(0.5)
    path = tmp_path / "model.pt2"
    export_model_record(
        str(path),
        {"model": model.serialize()},
        lower_kind="auto" if route == "dpa_canonical" else "graph",
        with_comm=False,
    )
    with DeepPot(path, auto_batch_size=False) as frozen:
        assert frozen.metadata["lower_input_kind"] == (
            "graph" if route == "portable" else route
        )
        if route == "portable":
            assert frozen.metadata["graph_edge_dtype"] == "float32"
            pair_film, mixing, spin, embedding = frozen.metadata[
                "charge_state_constants"
            ]
            assert pair_film and embedding and pair_film != embedding
            assert mixing == spin == ""
        with mock.patch.object(
            graph_compress,
            "dpa4c_graph_compress",
            wraps=graph_compress.dpa4c_graph_compress,
        ) as kernel:
            first = _charge_outputs(frozen, inputs, default)
            second = _charge_outputs(frozen, inputs, other)
            restored = _charge_outputs(frozen, inputs, default)
        assert kernel.call_count == 3
        assert all(
            call.kwargs["portable"] == (route == "portable")
            for call in kernel.call_args_list
        )
        with DeepPot(path) as fresh:
            independent = _charge_outputs(fresh, inputs, other)
        for name in baseline:
            np.testing.assert_allclose(
                second[name], independent[name], rtol=1e-6, atol=1e-6, err_msg=name
            )
            for prediction, target in ((first, baseline), (second, changed)):
                np.testing.assert_allclose(
                    prediction[name], target[name], atol=1e-5, rtol=1e-4, err_msg=name
                )
            np.testing.assert_allclose(
                restored[name], first[name], rtol=1e-6, err_msg=name
            )

        # Consecutive frames with the same charge state retain their input order.
        coords, cells, atom_types = inputs
        states = [default, default, other, default]
        frames = np.concatenate([coords, 0.8 * coords, coords, 0.6 * coords])
        references = [
            first,
            frozen.predict(frames[1:2], cells, atom_types, charge_spin=default),
            second,
            frozen.predict(frames[3:4], cells, atom_types, charge_spin=default),
        ]
        data = tmp_path / "dataset" / "set.000"
        data.mkdir(parents=True)
        np.savetxt(data.parent / "type.raw", atom_types, fmt="%d")
        np.save(data / "coord.npy", frames.reshape(len(states), -1))
        np.save(data / "box.npy", cells.repeat(len(states), axis=0))
        np.save(data / "charge_spin.npy", states)
        for key in ("energy", "force", "virial"):
            refs = np.concatenate([frame[key] for frame in references])
            np.save(data / f"{key}.npy", refs.reshape(len(states), -1))
        detail = tmp_path / "detail" if route == "portable" else None
        result = evaluate_dataset(frozen, str(data.parent), detail_file=detail)
        assert result.metrics["mae_e"].weight == len(states)
        for name in ("mae_e", "mae_f", "mae_v"):
            assert result.metrics[name].value < 1e-6
        if detail is not None:
            energies = np.concatenate([frame["energy"] for frame in references])
            assert np.diff(np.sort(energies.ravel())).min() > 1e-6
            np.testing.assert_allclose(
                np.loadtxt(detail.with_suffix(".e.out")),
                np.column_stack((energies, energies)),
                rtol=0,
                atol=1e-6,
            )

    _check_folded_batches(path, inputs)
    if route == "portable":
        _check_charge_ranges(path)
    if route == "dpa_canonical":
        _check_canonical_charge_inputs(path, inputs, other, uncompressed)
