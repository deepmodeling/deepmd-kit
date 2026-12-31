# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch descriptor parameters and versioned state."""

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import DescrptDPA4C as TensorDescriptor
from deepmd.execution.runtime import (
    env,
)

from .support import (
    evaluate,
)
from .tensors import (
    tensor_cluster,
    tensor_descriptor,
)


def test_serialization_preserves_parameters() -> None:
    descriptor = tensor_descriptor()
    with torch.no_grad():
        descriptor.radial_basis.adam_freqs.add_(0.7)
    data = descriptor.serialize()
    restored = TensorDescriptor.deserialize(data).to(env.DEVICE)
    original_parameters = dict(descriptor.named_parameters())
    restored_parameters = dict(restored.named_parameters())
    assert list(original_parameters) == list(restored_parameters)
    for name in original_parameters:
        torch.testing.assert_close(
            restored_parameters[name],
            original_parameters[name],
        )
    del data["radial_basis"]["@variables"]
    with pytest.raises(ValueError, match="adam_freqs"):
        TensorDescriptor.deserialize(data)


def test_low_precision_spin_references_survive_storage() -> None:
    """The reference reciprocal may exceed the FP16 range before multiplication."""
    for precision in ("float16", "bfloat16"):
        descriptor = tensor_descriptor(precision=precision, use_spin=[True, False])
        moments = torch.tensor(
            [[2e-6, 0.0, 0.0], [1.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=env.DEVICE,
            requires_grad=True,
        )
        types = torch.arange(2, device=env.DEVICE)
        reference = moments.new_tensor([2e-6, 1.0, 1.0])
        stored = reference.to(getattr(torch, precision))
        descriptor.spin.set_spin_reference(reference)
        restored = TensorDescriptor.deserialize(descriptor.serialize()).to(env.DEVICE)
        torch.testing.assert_close(restored.spin.spin_reference, stored, atol=0, rtol=0)
        scaled = restored.spin.conditioned_spin(moments, types)
        gain = torch.zeros_like(moments)
        gain[0] = stored[0].float().reciprocal()
        torch.testing.assert_close(scaled, (moments * gain).to(stored.dtype))
        (gradient,) = torch.autograd.grad(scaled.sum(), moments)
        torch.testing.assert_close(gradient, gain)


def test_strict_load_accepts_legacy_angular_keys() -> None:
    """Strict loading ignores the two obsolete angular tables and rejects unrelated keys."""
    descriptor = tensor_descriptor()
    state = descriptor.state_dict()
    width = 32
    state["angular_channel_index"] = torch.arange(width)
    state["angular_harmonic_index"] = torch.arange(width)
    restored = tensor_descriptor(seed=42)
    cluster = tensor_cluster()
    reference = evaluate(descriptor, *cluster)
    assert not torch.allclose(evaluate(restored, *cluster), reference)
    restored.load_state_dict(state)
    torch.testing.assert_close(
        evaluate(restored, *cluster),
        reference,
    )
    state["unknown"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unknown"):
        restored.load_state_dict(state)


def test_deserialization_preserves_version_one_raw_radial_basis() -> None:
    descriptor = tensor_descriptor()
    data = descriptor.serialize()
    radial_basis = data["radial_basis"]
    radial_basis["@version"] = 1
    radial_basis["config"]["exponent"] = 5
    radial_basis["config"]["apply_envelope"] = False
    restored = TensorDescriptor.deserialize(data).to(env.DEVICE)

    assert restored.radial_basis.envelope is None
    cluster = tensor_cluster()
    torch.testing.assert_close(
        evaluate(restored, *cluster),
        evaluate(descriptor, *cluster),
    )
