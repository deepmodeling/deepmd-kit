# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the dpmodel DPA4 (SeZM) LoRA adapters: the fine-tune freeze
policy and the ``LoRASO3`` contraction contract (torch imported lazily).
"""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4_nn.lora import (
    LoRASO2,
    LoRASO3,
    apply_lora_to_sezm,
    build_merged_state_dict,
    has_lora,
    merge_lora_into_base,
)

from .....cases.models.dpa4 import (
    jitter_zero_arrays,
)


def make_descriptor(**overrides: object) -> DescrptDPA4:
    kwargs = {
        "ntypes": 2,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "seed": 7,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs)


@pytest.mark.parametrize("kind", [LoRASO2, LoRASO3])
def test_bfloat16_adapter_merges_all_paths(kind: type[LoRASO2] | type[LoRASO3]) -> None:
    """Explicit flat records fold every alias at the stored parameter precision."""
    from deepmd.dpmodel.nn.network import (
        Identity,
    )

    layer = kind(
        lmax=2, in_channels=3, out_channels=4, precision="bfloat16", lora_rank=2, seed=3
    )
    data = layer.serialize()
    arrays = data["@variables"]
    key = "weight" if kind is LoRASO3 else "weight_m0"
    zero = build_merged_state_dict(layer)[key]
    assert zero.dtype == arrays[key].dtype
    np.testing.assert_array_equal(zero, arrays[key])
    rng = np.random.default_rng(11)
    for name, value in arrays.items():
        if name.startswith("B_"):
            value[...] = rng.normal(size=value.shape)
    layer = kind.deserialize(data)
    root = Identity()
    root.projections = [layer, layer]
    state = {
        f"task.projections.{i}.{name}": value
        for i in range(2)
        for name, value in arrays.items()
    }
    state["task.other"] = np.ones(1)
    merged = build_merged_state_dict(root, state, prefix="task.")
    assert merged is state
    expected = layer.merge_into_base().serialize()["@variables"]
    np.testing.assert_equal(
        merged,
        {
            "task.other": np.ones(1),
            **{
                f"task.projections.{i}.{name}": value
                for i in range(2)
                for name, value in expected.items()
            },
        },
    )
    a, b = ("A_by_l", "B_by_l") if kind is LoRASO3 else ("A_m0", "B_m0")
    delta = arrays[b].astype(np.float32) @ arrays[a].astype(np.float32)
    target = arrays[key].astype(np.float32) + delta.swapaxes(-1, -2)
    result = merged[f"task.projections.0.{key}"]
    assert result.dtype == arrays[key].dtype
    np.testing.assert_array_equal(result, target.astype(arrays[key].dtype))


def test_adapter_injection_and_descriptor_round_trip() -> None:
    """The flat descriptor record folds nonzero adapters into the base maps."""
    descriptor = DescrptDPA4.deserialize(
        jitter_zero_arrays(
            make_descriptor(grid_branch=[2, 2, 2], ffn_so3_grid=True).serialize(),
            np.random.default_rng(42),
        )
    )
    ffn = descriptor.blocks[0].ffns[0]
    ffn.prepare_inference_weights()
    coord = np.array([[[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]]])
    types = np.array([[0, 1]])
    nlist = np.array([[[1], [0]]])
    initial = descriptor(coord, types, nlist)[0]
    apply_lora_to_sezm(descriptor, rank=2)
    conv = descriptor.blocks[0].so2_conv.so2_linears[0]
    output = ffn.so3_linear_1
    assert isinstance(conv, LoRASO2) and conv.trainable
    assert isinstance(output, LoRASO3) and output.trainable
    assert not descriptor.type_embedding.trainable
    np.testing.assert_allclose(
        descriptor(coord, types, nlist)[0], initial, atol=1e-12, rtol=1e-12
    )
    conv.A_m0.fill(0.1)
    conv.B_m0.fill(0.1)
    with_so2 = descriptor(coord, types, nlist)[0]
    assert not np.allclose(with_so2, initial)
    output.A_by_l.fill(1.0)
    output.B_by_l.fill(1.0)
    adapted = descriptor(coord, types, nlist)[0]
    assert not np.allclose(adapted, with_so2)
    data = descriptor.serialize()
    np.testing.assert_allclose(
        data["@variables"]["blocks.0.so2_conv.so2_linears.0.weight_m0"],
        conv.weight_m0 + conv.scaling * (conv.B_m0 @ conv.A_m0).T,
        atol=1e-12,
        rtol=1e-12,
    )
    restored = DescrptDPA4.deserialize(data)
    assert has_lora(descriptor) and not has_lora(restored)
    merge_lora_into_base(descriptor)
    for model in (restored, descriptor):
        assert not has_lora(model)
        np.testing.assert_allclose(
            model(coord, types, nlist)[0], adapted, atol=1e-12, rtol=1e-12
        )


@pytest.mark.parametrize("n_focus", [1, 2])
def test_lora_so3_matches_separate_low_rank_maps(n_focus: int) -> None:
    """Apply the two low-rank factors separately at each degree and focus."""
    import torch

    lmax, cin, cout, rank = 2, 3, 4, 2
    mod = LoRASO3(
        lmax=lmax,
        in_channels=cin,
        out_channels=cout,
        n_focus=n_focus,
        precision="float64",
        trainable=True,
        seed=3,
        lora_rank=rank,
        lora_alpha=3.0,
    )
    rng = np.random.default_rng(11)
    # unlock the adapter: B is zero-initialised, which would hide a delta bug
    mod.B_by_l = rng.normal(size=mod.B_by_l.shape).astype(np.float64)

    coeff_dim = (lmax + 1) ** 2
    x = rng.normal(size=(5, coeff_dim, n_focus, cin))
    ref = np.empty((*x.shape[:-1], cout))
    for ell in range(lmax + 1):
        degree = slice(ell**2, (ell + 1) ** 2)
        for focus in range(n_focus):
            columns = slice(focus * cout, (focus + 1) * cout)
            features = x[:, degree, focus]
            base = features @ mod.weight[ell, :, columns]
            low_rank = (features @ mod.A_by_l[ell].T) @ mod.B_by_l[ell, columns].T
            ref[:, degree, focus] = base + (3.0 / rank) * low_rank

    out_np = np.asarray(mod.call(x))
    np.testing.assert_allclose(out_np, ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mod.call_scalar(x), ref[:, :1], rtol=1e-12, atol=1e-12)
    merged = mod.merge_into_base()
    np.testing.assert_allclose(merged(x), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        merged.call_scalar(x), ref[:, :1], rtol=1e-12, atol=1e-12
    )
    out_torch = mod.call(torch.from_numpy(x))
    np.testing.assert_allclose(
        out_torch.detach().cpu().numpy(), ref, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("parity", [False, True])
def test_lora_so2_symmetry_serialization_and_merge(parity: bool) -> None:
    """``LoRASO2`` preserves reflection symmetry, serialization, and weight merging."""
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        SO2Linear,
    )

    base = SO2Linear(
        lmax=2,
        mmax=2,
        parity=parity,
        in_channels=3,
        out_channels=4,
        n_focus=2,
        precision="float64",
        seed=5,
        trainable=True,
    )
    adapter = LoRASO2(**base.serialize()["config"], lora_rank=2)
    rng = np.random.default_rng(29)
    adapter.B_m0 = rng.normal(size=adapter.B_m0.shape).astype(np.float64)
    adapter.B_m = [
        rng.normal(size=weight.shape).astype(np.float64) for weight in adapter.B_m
    ]
    x = rng.normal(size=(2, 5, base.reduced_dim, 3)).astype(np.float64)
    output = np.asarray(adapter.call(x))
    assert np.max(np.abs(output - np.asarray(base.call(x)))) > 1e-6
    if parity:
        signs = np.ones(base.reduced_dim, dtype=np.float64)
        signs[np.asarray(base.neg_indices)] = -1.0
        np.testing.assert_allclose(
            np.asarray(adapter.call(x * signs[None, None, :, None])),
            output * signs[None, None, :, None],
            atol=1e-12,
            rtol=1e-12,
        )
    restored = LoRASO2.deserialize(adapter.serialize())
    merged = adapter.merge_into_base()
    merged_restored = SO2Linear.deserialize(merged.serialize())
    for module in (restored, merged, merged_restored):
        assert module.parity == parity
        np.testing.assert_allclose(
            np.asarray(module.call(x)), output, atol=1e-12, rtol=1e-12
        )
