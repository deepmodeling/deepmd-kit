# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native spin training, magnetic forces and model-level spin responses."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_neighbor_graph,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.profile import (
    supports_compression_profile,
)
from deepmd.execution.runtime import (
    env,
)

from .....cases.models.dpa4 import (
    tetrahedral_spin_configurations,
)
from .support import (
    SPIN_CONFIG,
)
from .tensors import (
    tensor_descriptor,
)


@pytest.mark.parametrize(
    ("precision", "channels", "node_count", "n_blocks"),
    [
        ("float32", 8, 0, 1),
        ("float32", 32, 2, 2),
        ("float64", 32, 0, 2),
        ("float64", 8, 2, 1),
    ],
)
def test_native_spin_graph_without_edges(
    precision: str, channels: int, node_count: int, n_blocks: int
) -> None:
    """The reference spin path supports zero nodes as well as isolated atoms."""
    descriptor = tensor_descriptor(
        precision=precision,
        channels=channels,
        n_blocks=n_blocks,
        use_spin=[True, False],
    ).eval()
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(1.0)
    dtype = getattr(torch, precision)
    graph = NeighborGraph(
        n_node=torch.tensor([node_count], dtype=torch.int64, device=env.DEVICE),
        n_local=torch.tensor([node_count], dtype=torch.int64, device=env.DEVICE),
        edge_index=torch.empty((2, 0), dtype=torch.int64, device=env.DEVICE),
        edge_vec=torch.empty((0, 3), dtype=dtype, device=env.DEVICE),
        edge_mask=torch.empty((0,), dtype=torch.bool, device=env.DEVICE),
    )
    spin = (
        torch.tensor([[1.0, -2.0, 0.5]] * node_count, dtype=dtype, device=env.DEVICE)
        .reshape(node_count, 3)
        .requires_grad_()
    )
    features = descriptor.call_graph(
        graph,
        torch.arange(node_count, dtype=torch.int64, device=env.DEVICE) % 2,
        spin=spin,
    )
    output, rot_mat = features.invariant, features.rot_mat
    assert output.shape == (node_count, descriptor.get_dim_out())
    assert output.dtype == dtype
    assert output.device == spin.device
    assert torch.isfinite(output).all()
    assert rot_mat is None
    onsite = output[:, descriptor.spin_output_slice()]
    onsite[:, 0].sum().backward()
    expected = torch.zeros_like(spin)
    if node_count:
        weight = descriptor.spin.adam_spin_vector_weight[0].detach()
        expected[0] = 2 * weight.square() * spin[0].detach()
    torch.testing.assert_close(spin.grad, expected)


def test_closed_gate_still_receives_a_gradient() -> None:
    """The gate multiplies the invariants linearly so it can open at zero."""
    descriptor = DescrptDPA4C(**SPIN_CONFIG).to(env.DEVICE)
    assert float(descriptor.spin.spin_gate.detach()) == 0.0
    graph, atype, spin = spin_cluster(seed=7)
    output = descriptor.call_graph(graph, atype, spin=spin).invariant
    output.sum().backward()
    gradient = descriptor.spin.spin_gate.grad
    assert gradient is not None
    assert float(gradient.abs().max()) > 1e-8


def test_a_stored_gate_round_trips() -> None:
    descriptor = DescrptDPA4C(**SPIN_CONFIG).to(env.DEVICE)
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(0.37)
    restored = DescrptDPA4C(**SPIN_CONFIG).to(env.DEVICE)
    restored.load_state_dict(descriptor.state_dict())
    assert float(restored.spin.spin_gate.detach()) == pytest.approx(0.37)


def spin_cluster(seed: int) -> tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
    """Draw positions and moments on the CPU for reproducible device inputs."""
    generator = torch.Generator().manual_seed(seed)
    coord = torch.randn(1, 6, 3, dtype=torch.float64, generator=generator) * 1.4
    atype = torch.tensor([[0, 1, 0, 1, 0, 1]], dtype=torch.long, device=env.DEVICE)
    spin = torch.randn(6, 3, dtype=torch.float64, generator=generator)
    graph = build_neighbor_graph(coord.to(env.DEVICE), atype, None, SPIN_CONFIG["rcut"])
    return graph, atype.reshape(-1), spin.to(env.DEVICE)


class TestSpinGradients:
    def setup_method(self) -> None:
        self.descriptor = DescrptDPA4C(**SPIN_CONFIG).to(env.DEVICE).eval()
        with torch.no_grad():
            self.descriptor.spin.spin_gate.fill_(1.0)
        self.graph, self.flat_atype, self.spin = spin_cluster(seed=5)

    def probe(self, spin: torch.Tensor) -> torch.Tensor:
        """Reduce the descriptor with fixed weights into a scalar probe."""
        output = self.descriptor.call_graph(
            self.graph, self.flat_atype, spin=spin
        ).invariant
        weights = torch.arange(
            1, output.shape[1] + 1, dtype=output.dtype, device=output.device
        )
        return (output * weights).sum()

    def test_spin_arrays_are_optimizer_visible(self) -> None:
        names = {name for name, _ in self.descriptor.named_parameters()}
        assert "spin.adam_spin_vector_weight" in names
        assert "spin.adam_spin_quadrupole_weight" in names
        assert "spin.spin_gate" in names
        # The per-type mask and the reference magnitudes are state, not
        # learned quantities.
        buffers = {name for name, _ in self.descriptor.named_buffers()}
        assert {"spin.spin_mask", "spin.spin_reference"} <= buffers

    def test_spin_feature_jacobian_matches_finite_differences(self) -> None:
        """Compare the descriptor Jacobian with finite differences of the spin components."""

        def descriptor_of_spin(spin: torch.Tensor) -> torch.Tensor:
            return self.descriptor.call_graph(
                self.graph, self.flat_atype, spin=spin
            ).invariant

        assert torch.autograd.gradcheck(
            descriptor_of_spin,
            (self.spin.clone().requires_grad_(True),),
        )

    def onsite_weights(self) -> list[torch.Tensor]:
        """Return the two per-type on-site spin weights.

        These are the only parameters indexed by atom type that read the
        moment value; the ordered spin tables are shared across types and are
        also weighted by the moment-independent magnetic coordination family.
        """
        return [
            self.descriptor.spin.adam_spin_vector_weight,
            self.descriptor.spin.adam_spin_quadrupole_weight,
        ]

    def test_non_magnetic_types_carry_no_magnetic_degree_of_freedom(self) -> None:
        spin = self.spin.clone().requires_grad_(True)
        (gradient,) = torch.autograd.grad(self.probe(spin), spin, create_graph=True)
        magnetic = self.flat_atype == 0
        assert not torch.count_nonzero(gradient[~magnetic])
        # A linear projection keeps a nonzero cotangent even at zero force.
        weights = self.onsite_weights()
        inactive = torch.autograd.grad(
            gradient[~magnetic].sum(), weights, retain_graph=True
        )
        active = torch.autograd.grad(gradient[magnetic].sum(), weights)
        for off, on in zip(inactive, active, strict=True):
            assert not torch.count_nonzero(off)
            assert on[0].abs() > 1e-8
            assert on[1] == 0

    def test_zero_spin_leaves_no_magnetic_force(self) -> None:
        spin = torch.zeros_like(self.spin).requires_grad_(True)
        (gradient,) = torch.autograd.grad(self.probe(spin), spin)
        assert torch.equal(gradient, torch.zeros_like(gradient))
        # Every route that reads the moment value is even in it, so the
        # on-site weights stay dormant in the demagnetized limit.
        self.descriptor.zero_grad()
        self.probe(torch.zeros_like(self.spin)).backward()
        for weight in self.onsite_weights():
            assert weight.grad is None or float(weight.grad.abs().max()) == 0.0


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


def test_exchange_mode_spin_rotation_and_magnetic_gradient() -> None:
    descriptor = DescrptDPA4C(
        **{**SPIN_CONFIG, "ntypes": 1, "use_spin": [True]}, spin_mode="exchange"
    ).to(env.DEVICE)
    with torch.no_grad():
        descriptor.spin.spin_gate.fill_(1.0)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.2, 0.3], [0.1, 1.1, -0.4]]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    atype = torch.zeros((1, 3), dtype=torch.int64, device=env.DEVICE)
    graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
    spin = torch.tensor(
        [[0.3, 0.4, 0.5], [-0.5, 0.1, 0.6], [0.2, -0.3, 0.1]],
        dtype=torch.float64,
        device=env.DEVICE,
        requires_grad=True,
    )
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=env.DEVICE,
    )
    output = descriptor.call_graph(graph, atype.reshape(-1), spin=spin).invariant
    gradient = torch.autograd.grad(output.sum(), spin)[0]
    rotated_spin = (spin.detach() @ rotation.T).requires_grad_()
    rotated = descriptor.call_graph(
        graph, atype.reshape(-1), spin=rotated_spin
    ).invariant
    rotated_gradient = torch.autograd.grad(rotated.sum(), rotated_spin)[0]
    torch.testing.assert_close(rotated, output, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        rotated_gradient, gradient @ rotation.T, atol=1e-12, rtol=1e-12
    )
    assert gradient.abs().max() > 1e-8


@pytest.mark.cpu_ci
@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_tetrahedral_spin_quadrupole_distinguishes_zero_total_moments(
    spin_mode: str,
) -> None:
    """Neighbour quadrupoles distinguish equal-magnitude compensated moments."""
    coord, atype, spin_a, spin_b = tetrahedral_spin_configurations()
    model = (
        get_model(
            {
                "type_map": ["Fe", "C"],
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 4.0,
                    "channels": 8,
                    "lmax": 2,
                    "n_radial": 4,
                    "precision": "float64",
                    "seed": 17,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [8],
                    "precision": "float64",
                    "seed": 19,
                },
                "spin": {"scheme": f"native:{spin_mode}", "use_spin": [True, False]},
            }
        )
        .to("cpu")
        .eval()
    )
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.1
                * torch.randn(
                    parameter.shape,
                    generator=generator,
                    dtype=parameter.dtype,
                )
            )
        model.atomic_model.descriptor.spin.spin_gate.fill_(1.0)
    portable = BaseModel.deserialize(model.serialize())
    descriptor = model.atomic_model.descriptor
    portable_descriptor = portable.atomic_model.descriptor
    torch_coord = torch.from_numpy(coord)
    torch_atype = torch.from_numpy(atype)
    graph = build_neighbor_graph(coord, atype, None, 4.0)
    torch_graph = build_neighbor_graph(torch_coord, torch_atype, None, 4.0)
    assert np.count_nonzero(graph.edge_mask) == 8

    outputs = []
    energies = []
    for spin in (spin_a, spin_b):
        output = portable_descriptor.call_graph(
            graph,
            atype.reshape(-1),
            spin=spin.reshape(-1, 3),
        ).invariant
        torch_spin = torch.from_numpy(spin)
        torch_output = descriptor.call_graph(
            torch_graph,
            torch_atype.reshape(-1),
            spin=torch_spin.reshape(-1, 3),
        ).invariant
        np.testing.assert_allclose(
            torch_output.detach().numpy(),
            output,
            atol=1e-12,
            rtol=1e-12,
            equal_nan=False,
        )
        energy = portable.call(coord, atype, spin)["energy"]
        torch_energy = model(torch_coord, torch_atype, spin=torch_spin)["energy"]
        np.testing.assert_allclose(
            torch_energy.detach().numpy(),
            energy,
            atol=1e-12,
            rtol=1e-12,
            equal_nan=False,
        )
        outputs.append(output)
        energies.append(energy)

    # The retained neighbour self-Gram follows the on-site/neighbour cross
    # Gram. Its equal radial weights give 4 rho^2 and 16 rho^2, respectively.
    quadrupole_self = (
        descriptor.readout.get_dim_out()
        + descriptor.spin.vector_gram_index.shape[0]
        + 1
    )
    assert outputs[0][0, quadrupole_self] > 1e-8
    np.testing.assert_allclose(
        outputs[1][0, quadrupole_self],
        4.0 * outputs[0][0, quadrupole_self],
        atol=1e-12,
        rtol=1e-12,
        equal_nan=False,
    )
    assert np.max(np.abs(outputs[0][0] - outputs[1][0])) > 1e-8
    np.testing.assert_allclose(
        outputs[0][1:], outputs[1][1:], atol=1e-12, rtol=0, equal_nan=False
    )
    assert np.max(np.abs(energies[0] - energies[1])) > 1e-8


@pytest.mark.cpu_ci
def test_inline_spin_preset_round_trip_trains_the_spin_gate() -> None:
    """A serialized inline spin model keeps its compression profile and trainable gate."""
    model = get_model(
        {
            "preset": "dpa4c-air-v20261111",
            "type_map": ["Fe", "C"],
            "descriptor": {"seed": 3},
            "fitting_net": {"seed": 5},
            "spin": {"scheme": "native:orbit", "use_spin": [True, False]},
        }
    ).to("cpu")
    assert model.atomic_model.descriptor.serialize()["@version"] == 5
    restored = type(model).deserialize(model.serialize()).to("cpu")
    descriptor = restored.atomic_model.descriptor
    assert supports_compression_profile(descriptor)
    coord = torch.tensor([[[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]]], dtype=torch.float32)
    atype = torch.tensor([[0, 1]], dtype=torch.int64)
    spin = torch.tensor([[[1.5, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32)
    out = restored(coord, atype, spin=spin)
    (out["energy"].sum() + out["force"].square().sum()).backward()
    gradient = descriptor.spin.spin_gate.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.abs().max() > 1e-8
