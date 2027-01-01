# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    SPIN_CONFIG,
    active_descriptor,
    evaluate,
    tensor_cluster,
)


def test_serialization_preserves_parameters() -> None:
    descriptor = active_descriptor()
    with torch.no_grad():
        descriptor.radial_basis.adam_freqs.add_(0.7)
    data = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(data).to(default_device())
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
        DescrptDPA4C.deserialize(data)


def test_low_precision_spin_references_survive_storage() -> None:
    """The reference reciprocal may exceed the FP16 range before multiplication."""
    for precision in ("float16", "bfloat16"):
        descriptor = active_descriptor(precision=precision, use_spin=[True, False])
        moments = torch.tensor(
            [[2e-6, 0.0, 0.0], [1.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=default_device(),
            requires_grad=True,
        )
        types = torch.arange(2, device=default_device())
        reference = moments.new_tensor([2e-6, 1.0, 1.0])
        stored = reference.to(getattr(torch, precision))
        descriptor.spin.set_spin_reference(reference)
        restored = DescrptDPA4C.deserialize(descriptor.serialize()).to(default_device())
        torch.testing.assert_close(restored.spin.spin_reference, stored, atol=0, rtol=0)
        scaled = restored.spin.conditioned_spin(moments, types)
        gain = torch.zeros_like(moments)
        gain[0] = stored[0].float().reciprocal()
        torch.testing.assert_close(scaled, moments * gain, atol=0, rtol=0)
        (gradient,) = torch.autograd.grad(scaled.sum(), moments)
        torch.testing.assert_close(gradient, gain)


def test_strict_load_accepts_legacy_angular_keys() -> None:
    """Strict loading ignores the two obsolete angular tables and rejects unrelated keys."""
    descriptor = active_descriptor()
    state = descriptor.state_dict()
    width = 32
    state["angular_channel_index"] = torch.arange(width)
    state["angular_harmonic_index"] = torch.arange(width)
    restored = active_descriptor(seed=42)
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
    descriptor = active_descriptor()
    data = descriptor.serialize()
    radial_basis = data["radial_basis"]
    radial_basis["@version"] = 1
    radial_basis["config"]["exponent"] = 5
    radial_basis["config"]["apply_envelope"] = False
    restored = DescrptDPA4C.deserialize(data).to(default_device())

    assert restored.radial_basis.envelope is None
    cluster = tensor_cluster()
    torch.testing.assert_close(
        evaluate(restored, *cluster),
        evaluate(descriptor, *cluster),
    )


def test_a_stored_gate_round_trips() -> None:
    descriptor = DescrptDPA4C(**SPIN_CONFIG).to(default_device())
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(0.37)
    restored = DescrptDPA4C(**SPIN_CONFIG).to(default_device())
    restored.load_state_dict(descriptor.state_dict())
    assert float(restored.spin.spin_gate.detach()) == pytest.approx(0.37)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("use_spin", "expected"), [([True, False], torch.float32), (None, torch.bfloat16)]
)
def test_restored_radial_compute_precision(
    use_spin: list[bool] | None, expected: torch.dtype
) -> None:
    descriptor = DescrptDPA4C(
        **{
            **SPIN_CONFIG,
            "precision": "float32",
            "use_spin": use_spin,
            "radial_modes": 2,
        }
    )
    restored = DescrptDPA4C.deserialize(descriptor.serialize()).cpu()
    radial = restored.radial_basis(torch.ones(1, 1, dtype=torch.float32, device="cpu"))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        hidden = restored.radial_embedding.call_hidden(radial)
        assert restored.radial_embedding.call_output(hidden).dtype == expected
        assert restored.radial_mode_head(hidden).dtype == expected
