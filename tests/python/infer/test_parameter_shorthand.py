# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check frame and site parameters before and after automatic batching."""

import warnings
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.config.factory import get_model as get_reference_model
from deepmd.dpmodel.serialization import (
    save_dp_model,
    serialize_model,
)
from deepmd.infer import (
    DeepEval,
)
from deepmd.infer.frames import (
    standardize_fparam_aparam,
)

_COORDS = np.array(
    [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.0, 0.0]],
    ]
)
_TYPES = np.array([0, 1, 0], dtype=np.int32)
_FPARAM = np.array([0.25, -0.5])
_APARAM = np.array([[0.1], [0.2], [0.3]])


def _config(descriptor: str, dim_aparam: int = 1, dim_fparam: int = 2) -> dict:
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": descriptor,
            "sel": [8, 6] if descriptor == "se_e2_a" else 14,
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "seed": 17,
        },
        "fitting_net": {
            "neuron": [8, 8],
            "numb_fparam": dim_fparam,
            "numb_aparam": dim_aparam,
            "seed": 17,
        },
    }


def _backend(
    descriptor: str,
    *,
    auto_batch_size: bool | int = False,
    dim_fparam: int = 2,
    dim_aparam: int = 1,
) -> DeepEval:
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    return DeepEval(
        get_model(_config(descriptor, dim_aparam=dim_aparam, dim_fparam=dim_fparam)),
        auto_batch_size=auto_batch_size,
        device="cpu",
    )


@pytest.mark.parametrize("suffix", [".dp", ".pt"])
def test_batch_views_and_parameter_order(
    tmp_path: Path, suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slice shared views by frame and preserve both conditioning axes."""
    monkeypatch.delenv("DP_INFER_BATCH_SIZE", raising=False)
    params = _config("se_e2_a", dim_aparam=2)
    path = str(tmp_path / f"model{suffix}")
    if suffix == ".dp":
        save_dp_model(path, serialize_model(get_reference_model(params)))
    else:
        from deepmd.execution.bindings.factory import (
            get_model,
        )

        from ...cases.training.checkpoints import (
            _save_pt_checkpoint,
        )

        _save_pt_checkpoint(get_model(params), params, path)
    atoms = len(_TYPES)
    inputs = _COORDS, np.tile(np.eye(3) * 10, (2, 1, 1)), _TYPES
    site = np.arange(atoms * 2, dtype=float).reshape(atoms, 2) / 10
    fparam = np.stack((_FPARAM, -_FPARAM))
    aparam = np.stack((site, site + 0.35))
    with DeepEval(path, auto_batch_size=False) as full:
        with pytest.raises(ValueError, match="dim_fparam=2"):
            full.predict(*inputs, aparam=aparam)
        with pytest.raises(ValueError, match="dim_aparam=2"):
            full.predict(*inputs, fparam=fparam)
        for axis, name in enumerate(("coordinates", "cells")):
            invalid_inputs = list(inputs)
            invalid_inputs[axis] = inputs[axis].reshape(2, -1).T
            with pytest.raises(ValueError, match=name):
                full.predict(*invalid_inputs, fparam=fparam, aparam=aparam)

        # A wrong channel width can have the same size as a valid shared input.
        for invalid, values in (
            ("fparam", fparam[:, :1]),
            ("aparam", aparam[:, :, :1]),
            ("aparam", aparam[:, :, 0]),
            ("aparam", aparam.swapaxes(0, 1)),
        ):
            data = {"fparam": fparam, "aparam": aparam, invalid: values}
            with pytest.raises(
                RuntimeError, match=rf"shared {invalid} values.*got shape"
            ):
                full.predict(*inputs, **data)

        fixed = _COORDS[:1], inputs[1][:1], _TYPES
        params = {"fparam": _FPARAM, "aparam": site}
        baseline = full.predict(*fixed, output="energy", **params)["energy"]
        for key, value in params.items():
            varied = {**params, key: value + 0.5}
            changed = full.predict(*fixed, output="energy", **varied)["energy"]
            assert not np.allclose(changed, baseline), key

        for fp, ap in ((_FPARAM, site), (_FPARAM, site[0]), (fparam, aparam)):
            expected = full.predict(
                *inputs,
                fparam=np.broadcast_to(fp, (2, 2)).copy(),
                aparam=np.broadcast_to(ap, (2, atoms, 2)).copy(),
            )
            with (
                DeepEval(path, auto_batch_size=atoms) as split,
                patch.object(
                    split.session, "_eval_model", wraps=split.session._eval_model
                ) as evaluate,
            ):
                actual = split.predict(
                    *inputs,
                    fparam=fp.ravel(),
                    aparam=ap.reshape(2, -1) if ap.ndim == 3 else ap,
                )
            assert actual.keys() == expected.keys() == {"energy", "force", "virial"}
            assert not np.allclose(actual["energy"][0], actual["energy"][1])
            for name in actual:
                np.testing.assert_allclose(
                    actual[name], expected[name], rtol=1e-10, atol=1e-10, equal_nan=True
                )
            assert [len(call.args[0]) for call in evaluate.call_args_list] == [1, 1]
            if fp is _FPARAM:
                for call in evaluate.call_args_list:
                    frame, atomic = call.args[3:5]
                    assert np.shares_memory(frame, fp) and not frame.flags.writeable
                    assert np.shares_memory(atomic, ap) and not atomic.flags.writeable


def test_reordered_elements_require_a_new_session(tmp_path: Path) -> None:
    """Element indices belong to the loaded weights, independent of the script."""
    from deepmd.inspection import (
        inspect_model,
    )

    config = _config("dpa1", 0, 0)
    path = str(tmp_path / "reordered.dp")
    with DeepEval(get_reference_model(config)) as dp:
        original = dp.eval(_COORDS, None, _TYPES)[0]
        model = dp.get_model()
        model.change_type_map(["O", "Ni"])
        with pytest.raises(ValueError, match="type map changed"):
            dp.predict(_COORDS, None, _TYPES)
        save_dp_model(path, serialize_model(model, config))
    with DeepEval(path) as dp:
        with patch("deepmd.dpmodel.serialization._read_variable") as read:
            task = inspect_model(path, ["type-map"])["tasks"]["Default"]
            assert task["type-map"] == dp.get_type_map() == ["O", "Ni"]
            assert inspect_model(path)["tasks"]["Default"]["type_map"] == ["Ni", "O"]
            read.assert_not_called()
        observed = inspect_model(path, ["observed-type"])["tasks"]["Default"]
        assert observed["observed-type"] == dp.get_observed_types()["observed_type"]
        np.testing.assert_allclose(dp.eval(_COORDS, None, 1 - _TYPES)[0], original)

    with _backend("dpa1", dim_aparam=0, dim_fparam=0) as dp:
        dp.get_model().change_type_map(["O", "Ni"])
        for evaluate in (dp.predict, dp.eval_descriptor):
            with pytest.raises(ValueError, match="type map changed"):
                evaluate(_COORDS, None, _TYPES)
        with pytest.raises(ValueError, match="type map changed"):
            dp.eval_typeebd()


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_live_pair_exclusions_require_a_new_search(descriptor: str) -> None:
    """A search cannot restore discarded edges after exclusions change."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    config = _config(descriptor, 0, 0)
    config["pair_exclude_types"] = [(0, 1)]
    args = _COORDS, None, _TYPES
    with DeepEval(get_model(config), device="cpu") as dp:
        original = dp.predict(*args)
        model = dp.get_model()
        model.atomic_model.reinit_pair_exclude([])
        for evaluate in (dp.predict, dp.eval_descriptor):
            with pytest.raises(ValueError, match="pair exclusions changed"):
                evaluate(*args)
        with DeepEval(model, device="cpu") as fresh:
            assert not np.allclose(fresh.predict(*args)["energy"], original["energy"])


def test_live_charge_default_follows_descriptor() -> None:
    """Shared defaults follow in-place edits and explicit states remain independent."""
    import torch

    from deepmd.execution.bindings.factory import (
        get_model,
    )

    from ...cases.models.dpa3 import (
        deployment_config,
    )

    config = deployment_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    args = _COORDS, None, _TYPES
    with DeepEval(get_model(config), device="cpu") as dp:
        original = dp.predict(*args)
        model = dp.get_model()
        descriptor = model.atomic_model.descriptor
        descriptor.default_chg_spin[:] = [2, 3]
        expected = dp.predict(*args, charge_spin=[[2, 3], [2, 3]])
        assert not np.allclose(original["energy"], expected["energy"])
        with DeepEval(model, device="cpu") as fresh:
            for actual in (dp.predict(*args), fresh.predict(*args)):
                for key, value in expected.items():
                    np.testing.assert_allclose(actual[key], value)
        descriptor.default_chg_spin = torch.tensor([0.0, 1.0], requires_grad=True)
        np.testing.assert_allclose(dp.predict(*args)["energy"], original["energy"])
        descriptor.default_chg_spin = torch.tensor([False, True])
        with pytest.raises(ValueError, match="real integers"):
            dp.predict(*args)
        descriptor.default_chg_spin = None
        assert not dp.has_default_chg_spin()
        with pytest.raises(ValueError, match="charge_spin is required"):
            dp.predict(*args)
        explicit = dp.predict(*args, charge_spin=[[0, 1], [0, 1]])
        for key, value in original.items():
            np.testing.assert_allclose(explicit[key], value)


def test_integral_positions_preserve_fractional_inputs() -> None:
    """Integral positions leave cell vectors and conditioning values unrounded."""
    coords = _COORDS[:1].astype(np.int32)
    cells = np.eye(3) * 3.75
    with DeepEval(get_reference_model(_config("se_e2_a"))) as evaluator:
        params = {
            "output": ("energy", "atom_energy"),
            "fparam": _FPARAM,
            "aparam": _APARAM,
        }
        reference = evaluator.predict(
            coords.astype(np.float64), cells, _TYPES, **params
        )
        actual = evaluator.predict(coords, cells, _TYPES, **params)
        for name in reference:
            np.testing.assert_array_equal(actual[name], reference[name])
        np.testing.assert_allclose(actual["atom_energy"].sum(1), actual["energy"])


def test_live_frame_default_follows_loaded_weights() -> None:
    """Loading weights updates an open session without changing explicit inputs."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    config = _config("se_e2_a", dim_aparam=0)
    config["fitting_net"]["default_fparam"] = _FPARAM.tolist()
    args = _COORDS, None, _TYPES
    with DeepEval(get_model(config), device="cpu") as evaluator:
        original = evaluator.predict(*args)
        config["fitting_net"]["default_fparam"] = (-_FPARAM).tolist()
        evaluator.get_model().load_state_dict(get_model(config).state_dict())
        expected = evaluator.predict(*args, fparam=-_FPARAM)
        assert not np.allclose(original["energy"], expected["energy"])
        for params, reference in (({}, expected), ({"fparam": _FPARAM}, original)):
            actual = evaluator.predict(*args, **params)
            for name, value in reference.items():
                np.testing.assert_allclose(actual[name], value)
        model = evaluator.get_model()
        model.get_fitting_net().default_fparam = _FPARAM.copy()
        np.testing.assert_allclose(
            evaluator.predict(*args)["energy"], original["energy"]
        )


def test_public_metadata_and_script_snapshots_are_isolated() -> None:
    """Mutating public metadata, script or observed types leaves the session intact."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )

    config = _config("se_e2_a", dim_aparam=0)
    config["fitting_net"]["default_fparam"] = _FPARAM.tolist()
    model = get_model(config)
    script = {**config, "info": {"observed_type": ["Ni", "O"]}}
    record = serialize_model(model, script)
    args = _COORDS, None, _TYPES
    with DeepEval(record, device="cpu") as evaluator:
        baseline = evaluator.predict(*args)
        metadata = evaluator.metadata
        metadata["type_map"].reverse()
        metadata["default_fparam"][0] = 99.0
        returned_script = evaluator.get_model_def_script()
        returned_script["type_map"].reverse()
        returned_script["info"]["observed_type"].append("Fe")
        observed = evaluator.get_observed_types()
        observed["observed_type"].append("Cu")

        assert evaluator.get_type_map() == ["Ni", "O"]
        assert evaluator.metadata["default_fparam"] == _FPARAM.tolist()
        assert evaluator.get_model_def_script()["type_map"] == ["Ni", "O"]
        assert evaluator.get_observed_types() == {
            "type_num": 2,
            "observed_type": ["Ni", "O"],
        }
        actual = evaluator.predict(*args)
        for name, value in baseline.items():
            np.testing.assert_allclose(actual[name], value, rtol=0, atol=0)

    with DeepEval(get_reference_model(config)) as reference:
        reference.metadata["type_map"].reverse()
        assert reference.get_type_map() == ["Ni", "O"]


def test_eval_parameter_shorthand() -> None:
    """Shared parameters produce the same energy and derivatives as explicit rows."""
    backend = _backend("se_e2_a")
    args = _COORDS, None, _TYPES
    shorthand = backend.predict(*args, fparam=_FPARAM.tolist(), aparam=_APARAM.tolist())
    expanded = backend.predict(
        *args,
        fparam=np.tile(_FPARAM, (len(_COORDS), 1)),
        aparam=np.tile(_APARAM, (len(_COORDS), 1, 1)),
    )
    assert shorthand.keys() == {"energy", "force", "virial"}
    for key, value in shorthand.items():
        np.testing.assert_allclose(value, expanded[key], err_msg=key)


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_eval_embedding_standardizes_parameter_shorthand(
    descriptor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The full batch and single-frame batches preserve shared and distinct inputs."""
    nframes, natoms, _ = _COORDS.shape
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", str(natoms))
    full = _backend(descriptor)
    split = _backend(descriptor, auto_batch_size=True)
    args = _COORDS, None, _TYPES

    def check_parameters(fparam: np.ndarray, aparam: np.ndarray) -> np.ndarray:
        reference = full.eval_embedding(
            *args,
            fparam=np.broadcast_to(fparam, (nframes, 2)).copy(),
            aparam=np.broadcast_to(aparam, (nframes, natoms, 1)).copy(),
            dtype="fp64",
        )
        params = {"fparam": fparam, "aparam": aparam}
        desc = split.eval_descriptor(*args, **params)
        atomic = split.eval_fitting_last_layer(*args, **params)
        for result in (
            full.eval_embedding(*args, **params, dtype="fp64"),
            split.eval_embedding(*args, **params, dtype="fp64"),
            (desc, atomic, atomic.sum(axis=1)),
        ):
            for actual, expected in zip(result, reference, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert not np.allclose(desc[0], desc[1])
        assert not np.allclose(atomic[0, 0], atomic[0, 1])
        return atomic

    shared = check_parameters(_FPARAM, _APARAM)
    check_parameters(_FPARAM, np.array([0.7]))
    # Change only the frame parameter in frame zero and only atomic parameters
    # in frame one. Both must reach the fitting network.
    varied = check_parameters(
        np.stack([-_FPARAM, _FPARAM]), np.stack([_APARAM, -_APARAM])
    )
    for frame in range(nframes):
        assert not np.allclose(shared[frame], varied[frame])

    if descriptor == "dpa1":
        # A full-graph descriptor does not consume fitting parameters.
        np.testing.assert_allclose(
            split.eval_descriptor(*args),
            full.eval_descriptor(*args, fparam=_FPARAM, aparam=_APARAM),
        )
    else:
        with pytest.raises(ValueError, match="aparam is required"):
            split.eval_descriptor(*args, fparam=_FPARAM)
    with pytest.raises(ValueError, match="fparam is required"):
        split.eval_embedding(*args, aparam=_APARAM)
    with pytest.raises(ValueError, match="aparam is required"):
        split.eval_embedding(*args, fparam=_FPARAM)
    with pytest.raises(RuntimeError, match=r"shared fparam values.*got shape"):
        split.eval_embedding(*args, fparam=_FPARAM[:1], aparam=_APARAM)


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_reversed_host_views_and_split_tail(
    descriptor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative-stride, read-only and non-native host views match copied controls."""
    monkeypatch.delenv("DP_INFER_BATCH_SIZE", raising=False)
    coords = np.concatenate((_COORDS, _COORDS[:1] + 0.2), axis=0)
    cells = np.stack([np.eye(3) * (10.0 + i) for i in range(3)], axis=0)
    rev_fp = np.stack((_FPARAM, -_FPARAM, _FPARAM * 0.5))[::-1]
    rev_ap = np.stack((_APARAM, _APARAM + 0.4, _APARAM - 0.2))[::-1]
    coords_1f, cells_1f = coords[::-1][2:3], cells[::-1][2:3]
    types_ro, cells_ro = _TYPES.copy(), cells[:1].copy()
    types_ro.setflags(write=False)
    cells_ro.setflags(write=False)

    with (
        _backend(descriptor, auto_batch_size=False) as full,
        _backend(descriptor, auto_batch_size=2 * len(_TYPES)) as split,
    ):
        expected = full.predict(
            coords, cells, _TYPES, fparam=rev_fp.copy(), aparam=rev_ap.copy()
        )
        assert not np.allclose(expected["energy"][0], expected["energy"][1])
        assert not np.allclose(expected["energy"][1], expected["energy"][2])
        with patch.object(
            split.session, "_eval_model", wraps=split.session._eval_model
        ) as evaluate:
            actual = split.predict(
                coords, cells, types_ro, fparam=rev_fp, aparam=rev_ap
            )
        for name in ("energy", "force", "virial"):
            np.testing.assert_allclose(
                actual[name], expected[name], rtol=1e-10, atol=1e-10
            )
        assert [len(call.args[0]) for call in evaluate.call_args_list] == [2, 1]
        for tail in evaluate.call_args_list[-1].args[3:5]:
            assert tail.flags.c_contiguous and any(s < 0 for s in tail.strides)

        for actual_arr, ref_arr in zip(
            split.eval_embedding(
                coords, cells, types_ro, fparam=rev_fp, aparam=rev_ap, dtype="fp64"
            ),
            full.eval_embedding(
                coords,
                cells,
                _TYPES,
                fparam=rev_fp.copy(),
                aparam=rev_ap.copy(),
                dtype="fp64",
            ),
            strict=True,
        ):
            np.testing.assert_allclose(actual_arr, ref_arr, rtol=1e-10, atol=1e-10)

        # Single-frame reversed slices keep negative axis-0 strides despite C-contiguity.
        assert coords_1f.flags.c_contiguous and coords_1f.strides[0] < 0
        assert cells_1f.flags.c_contiguous and cells_1f.strides[0] < 0
        act_1f = full.predict(
            coords_1f, cells_1f, types_ro, fparam=rev_fp[:1], aparam=rev_ap[:1]
        )
        for name in ("energy", "force", "virial"):
            np.testing.assert_allclose(
                act_1f[name], expected[name][:1], rtol=1e-10, atol=1e-10
            )
        hess_ref = full.predict(
            coords[:1],
            cells[:1],
            _TYPES,
            fparam=rev_fp[:1].copy(),
            aparam=rev_ap[:1].copy(),
            output="hessian",
        )["hessian"]
        hess_act = full.predict(
            coords_1f,
            cells_1f,
            types_ro,
            fparam=rev_fp[:1],
            aparam=rev_ap[:1],
            output="hessian",
        )["hessian"]
        np.testing.assert_allclose(hess_act, hess_ref, rtol=1e-10, atol=1e-10)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            be_out = full.predict(
                coords[:1].astype(">f8"),
                cells_ro,
                types_ro,
                fparam=rev_fp[0],
                aparam=rev_ap[0],
                output="energy",
            )["energy"]
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        np.testing.assert_allclose(
            be_out, expected["energy"][:1], rtol=1e-10, atol=1e-10
        )


def test_host_staging_zero_copy_and_empty_parameters() -> None:
    """Normal host arrays avoid copies; dim-0 models reject empty parameters."""
    import torch

    from deepmd.execution.runtime.tensor import (
        host_tensor,
    )

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    staged = host_tensor(arr, device="cpu")
    assert staged.dtype == torch.float32 and staged.data_ptr() == arr.ctypes.data
    column = np.ndarray((6, 1), dtype=arr.dtype, buffer=arr, strides=(4, 1))
    packed = host_tensor(column, device="cpu")
    assert packed.data_ptr() == column.ctypes.data
    np.testing.assert_array_equal(packed.numpy(), column)

    ro, be = np.broadcast_to(arr[:1], (2, 3)), arr.astype(">f4")[::-1][1:2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ro_t, be_t = host_tensor(ro, device="cpu"), host_tensor(be, device="cpu")
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert ro_t.dtype == be_t.dtype == torch.float32
    np.testing.assert_array_equal(ro_t.numpy(), ro)
    np.testing.assert_array_equal(be_t.numpy(), be)

    nframes, natoms, _ = _COORDS.shape
    with (
        _backend("se_e2_a", dim_fparam=0, dim_aparam=0) as sea,
        DeepEval(
            get_reference_model(_config("se_e2_a", dim_aparam=0, dim_fparam=0)),
            auto_batch_size=False,
        ) as ref,
    ):
        for evaluator in (sea, ref):
            with pytest.raises(ValueError, match="does not accept frame parameters"):
                evaluator.predict(_COORDS, None, _TYPES, fparam=[], output="energy")
            with pytest.raises(ValueError, match="does not accept atomic parameters"):
                evaluator.predict(
                    _COORDS,
                    None,
                    _TYPES,
                    aparam=np.empty((nframes, natoms, 0)),
                    output="energy",
                )

    fp_zero, ap_zero = standardize_fparam_aparam(
        np.array([0.5], dtype=np.float32),
        np.empty((nframes, 0, 1), dtype=np.float32),
        nframes,
        0,
        1,
        1,
    )
    assert fp_zero is not None and fp_zero.dtype == np.float32
    assert (
        ap_zero is not None
        and ap_zero.shape == (nframes, 0, 1)
        and ap_zero.dtype == np.float32
    )
