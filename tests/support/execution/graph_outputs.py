# SPDX-License-Identifier: LGPL-3.0-or-later
import torch


def assert_graph_outputs(
    actual: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    *,
    compact: bool = False,
    atomic: bool = False,
    atol: float = 8e-6,
    rtol: float = 1e-4,
) -> None:
    """Compare exported tensors with the autograd lower in the deployment layout."""
    for key, reference_key in (
        ("atom_energy", "energy"),
        ("energy", "energy_redu"),
        ("force", "energy_derv_r"),
        ("atom_virial", "energy_derv_c"),
        ("virial", "energy_derv_c_redu"),
    ):
        if not atomic and key.startswith("atom_"):
            continue
        expected = reference[reference_key]
        if key in ("force", "atom_virial", "virial"):
            expected = expected.squeeze(-2)
        if compact:
            if key != "atom_virial":
                expected = expected.double()
            if key in ("atom_virial", "virial"):
                expected = expected.unflatten(-1, (3, 3))
        assert torch.isfinite(expected).all(), key
        torch.testing.assert_close(actual[key], expected, atol=atol, rtol=rtol)
