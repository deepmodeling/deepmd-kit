# SPDX-License-Identifier: LGPL-3.0-or-later
"""Eligibility, frozen tables and charge state of compressed descriptors."""

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    compression_ineligibility_reason,
    mega_eligible,
    op_available,
)
from deepmd.execution.kernels.dpa4c.profile import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
    descriptor_profile,
)
from deepmd.execution.runtime import (
    env,
)

from .support import (
    CONFIG,
    SPIN_CONFIG,
    dense_inputs,
    evaluate,
)
from .tensors import (
    tensor_cluster,
    tensor_descriptor,
)


def test_compression_rejects_excluded_pairs() -> None:
    """The fused path lacks a type-exclusion branch."""
    excluded = tensor_descriptor(precision="float32", exclude_types=[[0, 1]])
    with pytest.raises(ValueError, match="type-exclusion branch"):
        excluded.enable_compression(0.5)
    # The exclusion is the only thing standing in the way.
    included = tensor_descriptor(precision="float32")
    included.enable_compression(0.5)
    assert included.compress


def test_compression_round_trip_preserves_frozen_descriptor() -> None:
    """Compression must depend on tensor values, not optimizer registration."""
    frozen = tensor_descriptor(precision="float32", trainable=False).eval()
    assert not tuple(frozen.radial_embedding.parameters())
    cluster = tensor_cluster()
    reference = evaluate(frozen, *cluster)

    frozen.enable_compression(0.5, table_stride_1=0.2)
    restored = DescrptDPA4C.deserialize(frozen.serialize()).to(env.DEVICE).eval()

    assert restored.trainable is False
    assert restored.compress
    assert not tuple(restored.radial_embedding.parameters())
    assert not any(parameter.requires_grad for parameter in restored.parameters())
    # The descriptor computes in single precision, so the comparison takes
    # the single-precision tolerances whatever the dtype of the output.
    torch.testing.assert_close(
        evaluate(restored, *cluster), reference, rtol=1.3e-6, atol=1e-5
    )


def test_compressed_fallback_keeps_the_applied_charge_state() -> None:
    descriptor = tensor_descriptor(
        precision="float32",
        n_blocks=2,
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    ).eval()
    head = descriptor.charge_spin_embedding.network.layers[-1]
    with torch.no_grad():
        head.w.fill_(0.1)
    reference = DescrptDPA4C.deserialize(descriptor.serialize()).to(env.DEVICE).eval()
    reference.default_chg_spin = [2.0, 3.0]
    cluster = tensor_cluster()
    expected = evaluate(reference, *cluster)
    assert not torch.allclose(expected, evaluate(descriptor, *cluster))
    descriptor.enable_compression(0.5)
    descriptor.apply_charge_state([2.0, 3.0])
    restored = DescrptDPA4C.deserialize(descriptor.serialize()).to(env.DEVICE).eval()
    for candidate in (descriptor, restored):
        assert candidate.get_default_chg_spin() == [2.0, 3.0]
        # The descriptor computes in fp32 before the dense ABI casts its output.
        torch.testing.assert_close(
            evaluate(candidate, *cluster), expected, rtol=1.3e-6, atol=1e-5
        )
        coord, atype, mapping, nlist = dense_inputs(candidate, *cluster)
        actual = candidate(
            coord,
            atype,
            nlist,
            mapping=mapping,
            charge_spin=torch.tensor([[0.0, 1.0]], device=env.DEVICE),
        )[0]
        torch.testing.assert_close(actual, expected, rtol=1.3e-6, atol=1e-5)


def test_compression_packs_further_blocks() -> None:
    """A descriptor with further blocks compresses, one record per block."""
    descriptor = DescrptDPA4C(
        **{**CONFIG, "rcut": [3.0, 2.5], "precision": "float32", "seed": 23},
        n_blocks=2,
    ).to(env.DEVICE)
    assert mega_eligible(descriptor)
    assert compression_ineligibility_reason(descriptor) is None
    descriptor.enable_compression(0.5)
    assert descriptor.compress_blocks.shape[0] == 1


def test_compression_covers_the_spin_families() -> None:
    """Magnetic tables are portable. The fused magnetic backward requires CUDA."""
    single = DescrptDPA4C(**{**SPIN_CONFIG, "precision": "float32"}).to(env.DEVICE)
    assert mega_eligible(single)
    assert op_available(spin=True) == (
        op_available() and backend_device_type() == "cuda"
    )
    single.enable_compression(0.5)
    assert single.compress
    assert single.compress_spin_pair.shape == (
        (single.ntypes + 1) ** 2,
        single.spin_channels,
        2,
    )
    assert single.compress_spin_type.shape == (single.ntypes + 1, 4)


@pytest.mark.cpu_ci
def test_descriptor_profile_zero_width_collisions() -> None:
    """The descriptor width uniquely identifies the spin layout of each profile."""
    for channels in SUPPORTED_CHANNELS:
        for lmax in SUPPORTED_LMAX:
            plain = descriptor_profile(channels, lmax, has_spin=False)
            widths = {plain.output_width}
            for mode in ("exchange", "orbit"):
                profile = descriptor_profile(
                    channels, lmax, has_spin=True, spin_mode=mode
                )
                widths.add(profile.output_width)
                resolved = descriptor_profile(
                    channels, lmax, has_spin=True, output_width=profile.output_width
                )
                assert resolved.spin_mode == mode
                assert resolved.moment_width == profile.moment_width
            assert len(widths) == 3, (channels, lmax, widths)
