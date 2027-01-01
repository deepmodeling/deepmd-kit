# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check scalar channels and rotation bases against explicit periodic slots."""

import numpy as np
import pytest
import torch
from dargs import (
    Argument,
)

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
    DescrptSeAttenV2,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
    RepFlowArgs,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.options.descriptor import (
    se,
)
from deepmd.dpmodel.options.descriptor.choices import (
    descrpt_hybrid_args,
)
from deepmd.dpmodel.options.descriptor.dpa4 import (
    descrpt_se_zm_args,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.water import (
    water_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)


def _water_statistics(descriptor: DescrptSeA) -> None:
    """Check fitted RMS scales and recover the centered scales of the water record."""
    coord, atype, box = water_inputs()
    descriptor.compute_input_stats(
        [
            {
                "r0": None,
                "coord": to_torch_tensor(coord),
                "atype": to_torch_tensor(atype),
                "box": to_torch_tensor(box.reshape(1, 3, 3)),
                "natoms": atype.shape[1],
            }
        ]
    )
    # Each center has five neighbors within the unswitched region. The diagonal
    # and the padding supply the fourteen vacant slots in the 19-slot record.
    delta = coord[0, None, :] - coord[0, :, None]
    lengths = box.reshape(3, 3).diagonal()
    delta -= lengths * np.rint(delta / lengths)
    distance = np.linalg.norm(delta, axis=-1, keepdims=True)
    assert distance.max() < 5.8
    vectors = delta / (distance + 1e-8) ** 2
    slots = np.pad(vectors, ((0, 0), (0, 13), (0, 0)))
    mean, scale = descriptor.get_stat_mean_and_stddev()
    np.testing.assert_array_equal(mean[:, :, 1:].cpu(), 0)
    centered = scale.clone()
    for index in range(2):
        values = slots[atype[0] == index]
        rms = np.sqrt(np.mean(values**2))
        np.testing.assert_allclose(scale[index, :, 1:].cpu(), rms, rtol=1e-10)
        centered[index, :, 1:] = float(values.std())
    descriptor.set_stat_mean_and_stddev(mean, centered)


def _check_features(
    case: str,
    descriptor: torch.nn.Module,
    *,
    mixed: bool = True,
    sort_types: bool = False,
    charge_spin: list[int] | None = None,
    atol: float = 1e-10,
    rtol: float = 1e-10,
) -> None:
    assert descriptor.get_ntypes() == 2
    assert descriptor.mixed_types() == mixed
    coord, atype, box = map(to_torch_tensor, water_inputs())
    box = box.reshape(1, 3, 3)
    if sort_types:
        order = atype[0].argsort(stable=True)
        coord, atype = coord[:, order], atype[:, order]
    if descriptor.requires_full_neighbors():
        graph = build_neighbor_graph(coord, atype, box, descriptor.get_rcut())
    else:
        precision = descriptor.ranked_edge_precision()
        graph = build_bounded_graph(
            coord,
            atype,
            box,
            descriptor.get_rcut(),
            descriptor.get_nsel(),
            edge_dtype=get_xp_precision(torch, precision)
            if precision is not None
            else None,
        )
    fields = (
        {} if charge_spin is None else {"charge_spin": coord.new_tensor([charge_spin])}
    )
    features, rotation, *_ = descriptor(graph, atype.flatten(), **fields)
    actual = {"features": features}
    if rotation is not None:
        actual["rotation"] = rotation
    assert_predictions(case, actual, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    ("case", "kind", "settings"),
    [
        ("se-a", "a", {}),
        (
            "se-a-pairs",
            "a",
            {"type_one_side": False, "exclude_types": [[0, 1]], "env_protection": 1e-2},
        ),
        ("se-a-float32", "a", {"precision": "float32", "resnet_dt": False}),
        (
            "se-a-statistics",
            "a",
            {
                "type_one_side": False,
                "env_protection": 1e-8,
                "activation_function": "tanh",
            },
        ),
        ("se-r", "r", {"type_one_side": True}),
        (
            "se-r-pairs",
            "r",
            {
                "precision": "float32",
                "type_one_side": True,
                "resnet_dt": False,
                "exclude_types": [[0, 1]],
            },
        ),
        ("se-t", "t", {}),
        (
            "se-t-pairs",
            "t",
            {
                "precision": "float32",
                "resnet_dt": False,
                "env_protection": 1e-2,
                "exclude_types": [[0, 1]],
            },
        ),
    ],
)
def test_smooth_features(case: str, kind: str, settings: dict) -> None:
    descriptor, arguments = {
        "a": (DescrptSeA, se.descrpt_se_a_args),
        "r": (DescrptSeR, se.descrpt_se_r_args),
        "t": (DescrptSeT, se.descrpt_se_t_args),
    }[kind]
    defaults = {"axis_neuron": 3, "type_one_side": True} if kind == "a" else {}
    data = {
        "sel": [9, 10],
        "rcut_smth": 5.8,
        "rcut": 6.0,
        "neuron": [6, 12, 24],
        "resnet_dt": True,
        "precision": "float64",
        "seed": 1145141919810,
        "activation_function": "relu",
        **defaults,
        **settings,
    }
    normalized = Argument("arg", dict, sub_fields=arguments()).normalize_value(data)
    tol = 1e-4 if data["precision"] == "float32" else 1e-10
    model = descriptor(**normalized)
    if case == "se-a-statistics":
        _water_statistics(model)
    _check_features(
        case,
        model,
        mixed=False,
        sort_types=kind == "t",
        atol=tol,
        rtol=tol,
    )


@pytest.mark.parametrize(
    ("case", "electronic", "options"),
    [
        ("se-t-electronic", True, {}),
        (
            "se-t-bias",
            False,
            {
                "set_davg_zero": False,
                "exclude_types": [[0, 1]],
                "smooth": False,
                "use_tebd_bias": True,
            },
        ),
    ],
)
def test_triplet_embedding(case: str, electronic: bool, options: dict) -> None:
    data = {
        "sel": [10],
        "rcut_smth": 3.5,
        "rcut": 4.0,
        "neuron": [2, 4, 8],
        "ntypes": 2,
        "tebd_dim": 4,
        "tebd_input_mode": "strip",
        "concat_output_tebd": True,
        "resnet_dt": True,
        "precision": "float64",
        "set_davg_zero": True,
        "smooth": True,
        "use_econf_tebd": electronic,
        "type_map": ["O", "H"] if electronic else None,
        "seed": 1145141919810,
        "activation_function": "relu",
        **options,
    }
    _check_features(case, DescrptSeTTebd(**data))


@pytest.mark.parametrize(
    ("case", "electronic", "options"),
    [
        ("dpa1-concat", False, {"tebd_input_mode": "concat", "temperature": 1.0}),
        ("dpa1-no-attention", True, {"tebd_input_mode": "concat", "attn_layer": 0}),
        (
            "dpa1-strip",
            True,
            {
                "tebd_input_mode": "strip",
                "normalize": False,
                "exclude_types": [[0, 1]],
                "set_davg_zero": False,
            },
        ),
        ("attention-v2", True, {}),
        (
            "attention-v2-pairs",
            False,
            {
                "type_one_side": False,
                "attn_dotr": False,
                "exclude_types": [[0, 1]],
                "set_davg_zero": False,
                "normalize": False,
                "temperature": 1.0,
            },
        ),
    ],
)
def test_attention_features(case: str, electronic: bool, options: dict) -> None:
    data = {
        "sel": [10],
        "rcut_smth": 5.8,
        "rcut": 6.0,
        "neuron": [6, 12, 24],
        "ntypes": 2,
        "axis_neuron": 3,
        "tebd_dim": 4,
        "attn": 20,
        "attn_layer": 2,
        "attn_dotr": True,
        "normalize": True,
        "temperature": None,
        "ln_eps": 1e-5,
        "concat_output_tebd": True,
        "resnet_dt": True,
        "type_one_side": True,
        "precision": "float64",
        "set_davg_zero": True,
        "use_econf_tebd": electronic,
        "type_map": ["O", "H"] if electronic else None,
        "seed": 1145141919810,
        "activation_function": "relu",
        **options,
    }
    if case.startswith("dpa1-"):
        descriptor = DescrptDPA1(smooth_type_embedding=True, trainable=False, **data)
    else:
        descriptor = DescrptSeAttenV2(**data)
    _check_features(case, descriptor)


@pytest.mark.parametrize(
    ("case", "initialization", "updates", "embedding"),
    [
        ("dpa2-three-body", {}, {}, {}),
        (
            "dpa2-electronic",
            {"use_three_body": False},
            {"direct_dist": False},
            {"use_econf_tebd": True},
        ),
        (
            "dpa2-residual",
            {"tebd_input_mode": "strip"},
            {"update_style": "res_residual", "update_residual_init": "const"},
            {
                "smooth": False,
                "trainable": True,
                "exclude_types": [[0, 1]],
                "add_tebd_to_repinit_out": False,
                "use_econf_tebd": True,
            },
        ),
    ],
)
def test_repformer_features(
    case: str, initialization: dict, updates: dict, embedding: dict
) -> None:
    repinit = {
        "rcut": 6.0,
        "rcut_smth": 5.8,
        "nsel": 10,
        "neuron": [6, 12, 24],
        "axis_neuron": 3,
        "tebd_dim": 4,
        "tebd_input_mode": "concat",
        "set_davg_zero": True,
        "activation_function": "relu",
        "type_one_side": False,
        "use_three_body": True,
        "three_body_sel": 8,
        "three_body_rcut": 4.0,
        "three_body_rcut_smth": 3.5,
    }
    repformer = {
        "rcut": 4.0,
        "rcut_smth": 3.5,
        "nsel": 8,
        "nlayers": 3,
        "g1_dim": 20,
        "g2_dim": 10,
        "axis_neuron": 3,
        "direct_dist": True,
        "update_g1_has_conv": True,
        "update_g1_has_drrd": True,
        "update_g1_has_grrg": True,
        "update_g1_has_attn": True,
        "update_g2_has_g1g1": True,
        "update_g2_has_attn": True,
        "update_h2": False,
        "attn1_hidden": 12,
        "attn1_nhead": 2,
        "attn2_hidden": 10,
        "attn2_nhead": 2,
        "attn2_has_gate": True,
        "activation_function": "relu",
        "update_style": "res_avg",
        "update_residual": 0.001,
        "update_residual_init": "norm",
        "set_davg_zero": True,
        "trainable_ln": True,
        "ln_eps": 1e-5,
        "use_sqrt_nnei": True,
        "g1_out_conv": True,
        "g1_out_mlp": True,
    }
    data = {
        "ntypes": 2,
        "repinit": RepinitArgs(**(repinit | initialization)),
        "repformer": RepformerArgs(**(repformer | updates)),
        "concat_output_tebd": True,
        "precision": "float64",
        "smooth": True,
        "trainable": False,
        "seed": 20240217,
        "type_map": ["O", "H"] if embedding.get("use_econf_tebd") else None,
        "add_tebd_to_repinit_out": True,
        **embedding,
    }
    _check_features(case, DescrptDPA2(**data), atol=1e-6)


@pytest.mark.parametrize(
    ("case", "flow", "conditions"),
    [
        ("dpa3-parallel", {}, {"trainable": False}),
        (
            "dpa3-compressed",
            {"a_compress_rate": 1, "optim_update": False},
            {"exclude_types": [[0, 1]]},
        ),
        (
            "dpa3-charge",
            {"a_compress_e_rate": 2, "edge_init_use_dist": False},
            {"add_chg_spin_ebd": True},
        ),
        (
            "dpa3-sequential",
            {
                "a_compress_rate": 1,
                "a_compress_e_rate": 2,
                "use_exp_switch": False,
                "use_dynamic_sel": False,
                "sequential_update": True,
            },
            {
                "use_loc_mapping": False,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [5.0, 1.0],
            },
        ),
    ],
)
def test_repflow_features(case: str, flow: dict, conditions: dict) -> None:
    repflow = {
        "n_dim": 20,
        "e_dim": 10,
        "a_dim": 8,
        "nlayers": 3,
        "e_rcut": 6.0,
        "e_rcut_smth": 5.0,
        "e_sel": 10,
        "a_rcut": 4.0,
        "a_rcut_smth": 3.5,
        "a_sel": 8,
        "a_compress_rate": 0,
        "a_compress_e_rate": 1,
        "a_compress_use_split": True,
        "optim_update": True,
        "edge_init_use_dist": True,
        "use_exp_switch": True,
        "use_dynamic_sel": True,
        "smooth_edge_update": True,
        "fix_stat_std": 0.3,
        "n_multi_edge_message": 1,
        "axis_neuron": 4,
        "update_angle": True,
        "update_style": "res_residual",
        "update_residual": 0.1,
        "update_residual_init": "const",
        "sequential_update": False,
    }
    data = {
        "ntypes": 2,
        "repflow": RepFlowArgs(**(repflow | flow)),
        "activation_function": "relu",
        "precision": "float64",
        "use_loc_mapping": True,
        "trainable": True,
        "seed": 20240217,
        **conditions,
    }
    _check_features(
        case,
        DescrptDPA3(**data),
        charge_spin=[3, 1] if conditions.get("add_chg_spin_ebd") else None,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("case", "options"),
    [
        ("dpa4-bessel", {"sel": 1}),
        ("dpa4-gaussian", {"basis_type": "gaussian", "s2_activation": [False, False]}),
        ("dpa4-glu", {"basis_type": "gaussian/fix", "so3_readout": "glu"}),
        (
            "dpa4-float32",
            {
                "precision": "float32",
                "grid_branch": [0, 0, 0],
                "basis_type": "gaussian",
            },
        ),
        ("dpa4-so3", {"ffn_so3_grid": True, "message_node_so3": True}),
        (
            "dpa4-grid",
            {"grid_branch": [0, 0, 0], "grid_mlp": True, "so3_readout": "mlp"},
        ),
    ],
)
def test_spherical_features(case: str, options: dict) -> None:
    data = {
        "ntypes": 2,
        "sel": 10,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "basis_type": "bessel",
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "trainable": False,
        "seed": 20251208,
        **options,
    }
    args = Argument(
        "arg", dict, sub_fields=[*descrpt_se_zm_args(), Argument("ntypes", int)]
    )
    descriptor = DescrptDPA4(**args.normalize_value(data))
    # Zero projections would hide the response to the periodic images.
    weights = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(17))
    descriptor = DescrptDPA4.deserialize(weights)
    tol = 1e-4 if data["precision"] == "float32" else 1e-10
    _check_features(case, descriptor, atol=tol, rtol=tol)


def test_hybrid_features() -> None:
    data = {
        "list": [
            {
                "type": "se_e2_r",
                "sel": [10, 10],
                "rcut_smth": 5.80,
                "rcut": 6.00,
                "neuron": [6, 12, 24],
                "resnet_dt": False,
                "type_one_side": True,
                "precision": "float64",
                "seed": 20240229,
                "activation_function": "relu",
            },
            {
                "type": "se_e2_a",
                "sel": [9, 11],
                "rcut_smth": 2.80,
                "rcut": 3.00,
                "neuron": [6, 12, 24],
                "axis_neuron": 3,
                "resnet_dt": True,
                "type_one_side": True,
                "precision": "float64",
                "seed": 20240229,
                "activation_function": "relu",
            },
        ]
    }
    args = Argument("arg", dict, sub_fields=descrpt_hybrid_args())
    descriptor = DescrptHybrid(**args.normalize_value(data))
    _check_features("hybrid", descriptor, mixed=False)
