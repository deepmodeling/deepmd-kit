# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting predictions for shared networks, element networks and input conditions."""

import numpy as np
import pytest
import torch
from dargs import (
    Argument,
)

from deepmd.dpmodel.fitting.heads.dipole import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.heads.dos import (
    DOSFittingNet,
)
from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    SeZMEnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.polarizability import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.dpmodel.options.model import fitting as fitting_args
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)


def _fit_mixed_frame_counts(model: torch.nn.Module) -> None:
    """Two batches contribute five frames and thirty atomic sites."""
    rng = np.random.default_rng(20240217)
    samples = [
        {
            "fparam": to_torch_tensor(rng.normal(size=(nf, 3))),
            "aparam": to_torch_tensor(rng.normal(size=(nf, 6, 3))),
            "find_fparam": True,
            "find_aparam": True,
        }
        for nf in (2, 3)
    ]
    model.compute_input_stats(samples, protection=1e-2)
    for key in ("fparam", "aparam"):
        data = torch.cat([sample[key].reshape(-1, 3) for sample in samples])
        torch.testing.assert_close(getattr(model, key + "_avg").flatten(), data.mean(0))
        torch.testing.assert_close(
            getattr(model, key + "_inv_std").flatten(), 1 / data.std(0, correction=0)
        )


@pytest.mark.parametrize(
    ("case", "kind", "mixed", "options"),
    [
        ("energy", "ener", True, {}),
        (
            "reference",
            "ener",
            True,
            {"numb_fparam": 1, "default_fparam": [1.0], "atom_ener": [-12345.6, None]},
        ),
        (
            "mask",
            "ener",
            False,
            {
                "precision": "float32",
                "resnet_dt": False,
                "numb_aparam": 1,
                "use_aparam_as_mask": True,
            },
        ),
        ("bfloat16", "ener", True, {"precision": "bfloat16"}),
        ("statistics", "ener", True, {"numb_fparam": 3, "numb_aparam": 3}),
        ("dos", "dos", True, {"numb_dos": 10}),
        (
            "typed-dos",
            "dos",
            False,
            {
                "precision": "float32",
                "resnet_dt": False,
                "numb_dos": 20,
                "numb_fparam": 1,
                "numb_aparam": 1,
            },
        ),
        (
            "intensive",
            "property",
            True,
            {"property_name": "foo", "intensive": True, "task_dim": 1},
        ),
        (
            "extensive",
            "property",
            False,
            {
                "precision": "float32",
                "resnet_dt": False,
                "property_name": "foo",
                "intensive": False,
                "task_dim": 3,
                "numb_fparam": 1,
                "numb_aparam": 1,
            },
        ),
        ("dipole", "dipole", True, {}),
        ("typed-dipole", "dipole", False, {"precision": "float32", "resnet_dt": False}),
        ("polar", "polar", True, {}),
        ("typed-polar", "polar", False, {"precision": "float32", "resnet_dt": False}),
        ("dpa4", "dpa4", False, {"neuron": [16, 16], "activation_function": "silu"}),
        (
            "derived-width",
            "dpa4",
            True,
            {
                "neuron": [0],
                "activation_function": "silu",
                "resnet_dt": False,
                "seed": 20251208,
            },
        ),
        (
            "shared-dpa4",
            "dpa4",
            True,
            {
                "neuron": [16, 16],
                "activation_function": "silu",
                "resnet_dt": False,
                "seed": 20251208,
                "precision": "float32",
            },
        ),
    ],
)
def test_fitting_inputs(case: str, kind: str, mixed: bool, options: dict) -> None:
    fitting, arguments, output = {
        "ener": (EnergyFittingNet, fitting_args.fitting_ener, "energy"),
        "dos": (DOSFittingNet, fitting_args.fitting_dos, "dos"),
        "property": (PropertyFittingNet, fitting_args.fitting_property, "foo"),
        "dipole": (DipoleFitting, fitting_args.fitting_dipole, "dipole"),
        "polar": (PolarFitting, fitting_args.fitting_polar, "polarizability"),
        "dpa4": (SeZMEnergyFittingNet, fitting_args.fitting_sezm_ener, "energy"),
    }[kind]
    data = {
        "neuron": [5, 5, 5],
        "resnet_dt": True,
        "activation_function": "relu",
        "precision": "float64",
        "seed": 20240217,
        **options,
    }
    normalized = Argument("arg", dict, sub_fields=arguments()).normalize_value(data)
    rng = np.random.default_rng(data["seed"])
    features = to_torch_tensor(rng.normal(size=(1, 6, 20)))
    atype = to_torch_tensor(np.array([[0, 0, 1, 1, 1, 1]], dtype=np.int32))
    fields = {}
    if data.get("numb_fparam") and data.get("default_fparam") is None:
        fields["fparam"] = to_torch_tensor(rng.normal(size=(1, data["numb_fparam"])))
    if data.get("use_aparam_as_mask"):
        fields["aparam"] = features.new_tensor([1, 0, 1, 0, 0, 1]).reshape(1, 6, 1)
    elif width := data.get("numb_aparam"):
        fields["aparam"] = to_torch_tensor(rng.normal(size=(1, 6, width)))
    if kind in ("dipole", "polar"):
        normalized["embedding_width"] = 30
        fields["gr"] = to_torch_tensor(rng.normal(size=(1, 6, 30, 3)))
    if kind == "dipole" and not mixed:
        normalized["exclude_types"] = [1]
    model = fitting(ntypes=2, dim_descrpt=20, mixed_types=mixed, **normalized)
    if case == "statistics":
        _fit_mixed_frame_counts(model)
    prediction = model(features, atype, **fields)[output]
    tolerance = {
        "float64": 1e-10,
        "float32": 1e-3 if kind == "polar" else 1e-4,
        "bfloat16": torch.finfo(torch.bfloat16).eps,
    }
    tol = tolerance[data["precision"]]
    assert_predictions(f"fit-{case}", {output: prediction}, atol=tol, rtol=tol)
