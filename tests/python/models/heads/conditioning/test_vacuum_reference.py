# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conditioned isolated-atom references and their deployment constants."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def _fitting(**kwargs: Any) -> InvarFitting:
    head = InvarFitting(
        "energy",
        3,
        8,
        1,
        neuron=[6, 6],
        type_map=["O", "H", "B"],
        bias_atom=np.array([[1.5], [-0.75], [0.125]]),
        vacuum_ref=True,
        precision="float64",
        seed=GLOBAL_SEED,
        **kwargs,
    ).to(default_device())
    if head.dim_case_embd:
        head.set_case_embd(1)
    return head


@pytest.fixture
def inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
    features = torch.randn(
        2, 5, 8, generator=rng, dtype=torch.float64, device=default_device()
    )
    types = torch.tensor([[0, 1, 2, 2, 1], [1, 0, 2, 0, 1]], device=default_device())
    vacuum = torch.randn(
        3, 8, generator=rng, dtype=torch.float64, device=default_device()
    )
    return features, types, vacuum


@pytest.mark.parametrize(
    ("mixed", "nfp", "nap", "ncase", "mask"),
    [
        (True, 0, 0, 0, False),
        (False, 0, 0, 2, False),
        (True, 2, 0, 2, False),
        (False, 2, 0, 0, False),
        (True, 0, 1, 0, False),
        (False, 0, 1, 2, False),
        (True, 2, 1, 2, False),
        (False, 2, 1, 0, False),
        (True, 0, 1, 2, True),
        (False, 2, 1, 0, True),
    ],
)
def test_conditioned_reference(
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mixed: bool,
    nfp: int,
    nap: int,
    ncase: int,
    mask: bool,
) -> None:
    """Subtract the isolated output at the actual site conditions, retaining its bias."""
    features, types, table = inputs
    head = _fitting(
        mixed_types=mixed,
        numb_fparam=nfp,
        numb_aparam=nap,
        dim_case_embd=ncase,
        use_aparam_as_mask=mask,
    )
    plain = InvarFitting.deserialize({**head.serialize(), "vacuum_ref": False}).to(
        default_device()
    )
    frame = features[:, 0, :nfp] if nfp else None
    site = features[..., -nap:] if nap else None
    # A site-specific reference can differ even between atoms of the same type.
    vacuum = features.flip(-1) if nap and nfp and not mask else table
    isolated = table[types] if vacuum is table else vacuum
    params = {"fparam": frame, "aparam": site}
    bias = features.new_tensor([1.5, -0.75, 0.125])[types, None]
    at_rest = head(isolated, types, vacuum_descriptor=vacuum, **params)["energy"]
    torch.testing.assert_close(at_rest, bias, rtol=1e-10, atol=1e-10)
    unshifted = plain(features, types, **params)["energy"]
    expected = unshifted - plain(isolated, types, **params)["energy"] + bias
    actual = head(features, types, vacuum_descriptor=vacuum, **params)["energy"]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    if mask:
        zeroed = head(
            features,
            types,
            fparam=frame,
            aparam=torch.zeros_like(site),
            vacuum_descriptor=vacuum,
        )["energy"]
        torch.testing.assert_close(zeroed, actual, rtol=0, atol=0)

    for fitting, reference, target in (
        (plain, None, unshifted),
        (head, vacuum, expected),
    ):
        if reference is not None and reference.ndim == 3:
            reference = reference.reshape(-1, 1, features.shape[-1])
        flat = fitting.call_graph(
            features.flatten(0, 1),
            types.flatten(),
            fparam=frame.repeat_interleave(types.shape[1], dim=0) if nfp else None,
            aparam=site.flatten(0, 1) if nap else None,
            vacuum_descriptor=reference,
        )["energy"]
        torch.testing.assert_close(flat, target.flatten(0, 1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("ncase", [0, 2])
def test_fold_static_reference(
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], mixed: bool, ncase: int
) -> None:
    features, types, table = inputs
    head = _fitting(mixed_types=mixed, dim_case_embd=ncase)
    expected = head(features, types, vacuum_descriptor=table)["energy"]
    head.fold_vacuum_reference(table)
    assert not head.vacuum_ref
    torch.testing.assert_close(
        head(features, types)["energy"], expected, rtol=1e-10, atol=1e-10
    )


def test_fold_conditioned_reference(
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """A stored table is local to deployment and the current element order."""
    features, types, table = inputs
    head = _fitting(numb_aparam=1)
    site = features[..., :1]
    expected = head(features, types, aparam=site, vacuum_descriptor=table)["energy"]
    head.fold_vacuum_reference(table)
    assert head.vacuum_ref and not head.needs_vacuum_descriptor()
    torch.testing.assert_close(
        head(features, types, aparam=site)["energy"], expected, rtol=1e-10, atol=1e-10
    )
    restored = InvarFitting.deserialize(head.serialize()).to(default_device())
    assert restored.needs_vacuum_descriptor()
    actual = restored(features, types, aparam=site, vacuum_descriptor=table)["energy"]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    head.change_type_map(["B", "O", "H"])
    assert head.needs_vacuum_descriptor()


def test_vacuum_configuration(
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    features, types, table = inputs
    head = _fitting(atom_ener=[None] * 3)
    assert head.vacuum_ref
    with pytest.raises(ValueError, match="exclusive"):
        _fitting(atom_ener=[1.0, None, None])
    with pytest.raises(ValueError):
        head(features, types)
    with pytest.raises(ValueError):
        head(features, types, vacuum_descriptor=table[:, :-1])
    data = head.serialize()
    assert data["vacuum_ref"]
    assert InvarFitting.deserialize(data).vacuum_ref
    del data["vacuum_ref"]
    assert not InvarFitting.deserialize({**data, "@version": 4}).vacuum_ref
