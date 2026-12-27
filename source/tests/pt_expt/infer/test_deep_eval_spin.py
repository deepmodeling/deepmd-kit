# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare virtual-spin checkpoints and exported models with the same eager weights."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime import (
    env,
)

from .test_deep_eval_metadata_only import (
    _strip_extra_model_json,
)

SPIN_CONFIG = {
    "type_map": ["Ni", "O"],
    "descriptor": {
        "type": "se_atten",
        "sel": 30,
        "rcut_smth": 2.0,
        "rcut": 6.0,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "attn": 5,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": True,
        "temperature": 1.0,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5, 5],
        "resnet_dt": True,
        "seed": 1,
    },
    "spin": {
        "use_spin": [True, False],
        "virtual_scale": [0.3140, 0.0],
    },
}

COORD = np.array(
    [
        12.83,
        2.56,
        2.18,
        12.09,
        2.87,
        2.74,
        0.25,
        3.32,
        1.68,
        3.36,
        3.00,
        1.81,
        3.51,
        2.51,
        2.60,
        4.27,
        3.22,
        1.56,
    ],
    dtype=np.float64,
)
SPIN = np.array(
    [
        0.13,
        0.02,
        0.03,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.14,
        0.10,
        0.12,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)
ATYPE = [0, 1, 1, 0, 1, 1]
BOX = np.array([13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0], dtype=np.float64)


def _assert_fitting_output_defs_match(full_eval: DeepEval, meta_eval: DeepEval) -> None:
    """Assert that metadata rebuilds the same fitting output definitions."""
    full_defs = full_eval._model_output_def.def_outp.get_data()
    meta_defs = meta_eval._model_output_def.def_outp.get_data()
    assert full_defs.keys() == meta_defs.keys()
    attrs = (
        "shape",
        "reducible",
        "r_differentiable",
        "c_differentiable",
        "atomic",
        "category",
        "r_hessian",
        "magnetic",
        "intensive",
    )
    for name, full_def in full_defs.items():
        meta_def = meta_defs[name]
        for attr in attrs:
            assert getattr(meta_def, attr) == getattr(full_def, attr)


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "conditioned"])
def spin_model(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[SpinEnergyModel, Path, dict]:
    """Build the checkpoint and portable record from a single set of weights."""
    config = copy.deepcopy(SPIN_CONFIG)
    if request.param:
        config["fitting_net"].update(numb_fparam=1, default_fparam=[0.5], numb_aparam=2)
    record = get_model_dp(copy.deepcopy(config)).serialize()
    model = SpinEnergyModel.deserialize(copy.deepcopy(record)).to(env.DEVICE).eval()
    path = tmp_path_factory.mktemp("spin") / "model.pt"
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
    torch.save({"model": wrapper.state_dict()}, path)
    return model, path, {"model": record, "model_def_script": config}


@pytest.mark.parametrize("suffix", [".pte", ".pt2"])
def test_spin_inference(
    spin_model: tuple[SpinEnergyModel, Path, dict], suffix: str
) -> None:
    """Energy, forces, virial, magnetism and per-atom energies match eager."""
    model, checkpoint, data = spin_model
    output = checkpoint.with_suffix(suffix)
    deserialize_to_file(str(output), copy.deepcopy(data))

    direct = DeepPot(str(checkpoint))
    frozen = DeepPot(str(output))
    natoms = len(ATYPE)
    conditioned = bool(model.get_dim_aparam())
    ap = np.linspace(0.0, 0.5, 2 * natoms) if conditioned else None
    for dp in (direct, frozen):
        assert dp.has_spin and dp.use_spin == [True, False]
        assert dp.has_default_fparam() is conditioned
        with pytest.raises(ValueError, match="no `spin` argument was provided"):
            dp.eval(COORD, BOX, ATYPE, aparam=ap)
        if conditioned:
            with pytest.raises(ValueError, match="aparam is required"):
                dp.eval(COORD, BOX, ATYPE, spin=SPIN)
            inputs = COORD, BOX, ATYPE
            default = dp.eval(*inputs, spin=SPIN, aparam=ap)
            explicit = dp.eval(*inputs, spin=SPIN, aparam=ap, fparam=[0.5])
            for actual, expected in zip(default, explicit, strict=True):
                np.testing.assert_allclose(actual, expected, atol=1e-10)
            for kwargs in ({"aparam": ap + 0.5}, {"aparam": ap, "fparam": [1.0]}):
                energy = dp.eval(*inputs, spin=SPIN, **kwargs)[0]
                assert not np.allclose(energy, default[0])

    assert frozen.get_ntypes_spin() == 0
    frames = [(COORD, BOX, ATYPE, SPIN), (COORD, None, ATYPE, SPIN)]
    if not conditioned:
        # A virtual site lies inside the cutoff although its owner lies
        # outside. The small periodic cell also requires a second image.
        pair = np.array([0.0, 0.0, 0.0, 6.1, 0.0, 0.0])
        moments = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
        cell = np.diag([6.2, 13.0, 13.0]).reshape(-1)
        frames.extend(
            [
                (pair[:3], None, [0], moments[:3]),
                (pair, None, [0, 0], moments),
                (pair, cell, [0, 0], -moments),
            ]
        )
    for coord, box, atype, spin in frames:
        natoms = len(atype)
        reference = model(
            torch.as_tensor(
                coord.reshape(1, natoms, 3), device=env.DEVICE
            ).requires_grad_(),
            torch.tensor([atype], dtype=torch.long, device=env.DEVICE),
            torch.as_tensor(spin.reshape(1, natoms, 3), device=env.DEVICE),
            None if box is None else torch.as_tensor(box[None], device=env.DEVICE),
            fparam=torch.tensor([[0.5]], device=env.DEVICE, dtype=torch.float64)
            if conditioned
            else None,
            aparam=torch.as_tensor(ap.reshape(1, natoms, 2), device=env.DEVICE)
            if conditioned
            else None,
        )
        eager = direct.eval(coord, box, atype, atomic=True, spin=spin, aparam=ap)
        observed = frozen.eval(coord, box, atype, atomic=True, spin=spin, aparam=ap)
        assert [value.shape for value in observed] == [
            (1, 1),
            (1, natoms, 3),
            (1, 9),
            (1, natoms, 1),
            (1, natoms, 9),
            (1, natoms, 3),
            (1, natoms, 1),
        ]

        # The eager reference exposes reduced virial only.
        keys = (
            "energy",
            "force",
            "virial",
            "atom_energy",
            None,
            "force_mag",
            "mask_mag",
        )
        for key, actual, expected in zip(keys, observed, eager, strict=True):
            if key is not None:
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(
                    actual.reshape(-1),
                    reference[key].detach().cpu().numpy().reshape(-1),
                    rtol=1e-10,
                    atol=1e-10,
                    err_msg=key,
                )
        reduced = frozen.eval(coord, box, atype, spin=spin, aparam=ap)
        for actual, expected in zip(reduced, observed[:3] + observed[5:], strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    if suffix == ".pte" and not conditioned:
        meta = checkpoint.with_name("metadata_only.pte")
        _strip_extra_model_json(output, meta)
        metadata = DeepPot(str(meta))
        assert metadata.has_spin == frozen.has_spin
        assert metadata.use_spin == frozen.use_spin
        assert metadata.get_ntypes_spin() == frozen.get_ntypes_spin()
        _assert_fitting_output_defs_match(frozen.deep_eval, metadata.deep_eval)
        full = frozen.eval(COORD, BOX, ATYPE, atomic=True, spin=SPIN)
        other = metadata.eval(COORD, BOX, ATYPE, atomic=True, spin=SPIN)
        for actual, expected in zip(other, full, strict=True):
            np.testing.assert_array_equal(actual, expected)
