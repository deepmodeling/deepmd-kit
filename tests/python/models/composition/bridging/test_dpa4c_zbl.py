# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test the learned and analytical contributions to DPA4C bridging.

Each DPA4C block uses the clamped separation for its envelope. The radial
input stays constant up to the inner threshold and smoothly returns to the
true separation at the data edge. Bond directions and the analytical term
use the original geometry.
"""

import copy
import dataclasses
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.sharing import (
    preprocess_shared_params,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    LinearEnergyModel,
)
from deepmd.dpmodel.definition.bridging import (
    expand_bridging_method,
)
from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_TRUNCATION,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.binding.samples import (
    sample_geometry,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.geometry.compact import (
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.kernels.device.nv.readout.dpa4c import (
    all_shapes_available,
)
from deepmd.execution.kernels.dpa4c import (
    readout,
)
from deepmd.execution.kernels.dpa4c.availability import (
    ef_op_available,
)
from deepmd.execution.kernels.dpa4c.readout import (
    dpa4c_canonical_compress_energy_force,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.optimizer.hybrid_muon import (
    parameter_roles,
)
from tests.cases.model_inputs.dpa4c import _compressed_config as compressed_dpa4c
from tests.cases.model_inputs.parameters import (
    perturb_weights,
)
from tests.cases.reference.physics.zbl import (
    ZBLReference,
)
from tests.support.deployment.artifacts.responses import (
    ENERGY_OUTPUTS,
)
from tests.support.execution.graph_outputs import (
    assert_graph_outputs,
)
from tests.support.execution.tracing import (
    graph_example,
    graph_shapes,
    trace_graph,
)

TYPE_MAP = ["O", "H", "He"]
ZBL = ZBLReference(TYPE_MAP, DEFAULT_TRUNCATION)
CLAMP = 0.75
RADII = covalent_radii_from_type_map(TYPE_MAP)
PLAIN_CONFIG = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "channels": 16,
        "lmax": 2,
        "n_radial": 8,
        "radial_modes": 2,
        "precision": "float64",
        "seed": 7,
    },
    "fitting_net": {"neuron": [16, 16], "precision": "float64", "seed": 7},
}
ZBL_CONFIG = {
    **PLAIN_CONFIG,
    "bridging_method": "zbl",
    "bridging_clamp": CLAMP,
}
# One O-He pair whose separation is set per test, among atoms that keep every
# other pair beyond the data edge of its type pair, where the clamp is the
# identity.
ATYPE = np.array([0, 2, 1, 1])
DIRECTION = np.array([0.8, 0.36, -0.48])
ENVIRONMENT = np.array([[-0.4, 0.9, 0.3], [0.2, -0.5, 1.2]])
#: Magnetic moments of the cluster, in Bohr magnetons.
SPIN = np.array([[0.0, 0.0, 1.4], [0.9, -0.3, 0.2], [-0.5, 1.1, 0.0], [0.3, 0.2, -0.8]])


def _cluster(distance: float) -> np.ndarray:
    return np.concatenate([np.zeros((1, 3)), distance * DIRECTION[None], ENVIRONMENT])


#: An oxygen and a helium atom, whose separation a dimer test sets.
DIMER = np.array([0, 2])


def _dimer(distance: float) -> np.ndarray:
    return np.array([[0.0, 0.0, 0.0], distance * DIRECTION])


def test_bridging_adds_the_analytical_energy_with_long_range() -> None:
    """Adding ZBL changes only the close pair, with charges and clamp held fixed."""
    config = {**ZBL_CONFIG, "long_range": {"type": "latent_charge"}}
    model = build(config).to(default_device()).eval()
    learned, inner = model.atomic_model.models
    assert learned.long_range is not None
    distances = (0.45, 2.0)
    energies = [_evaluate(model, _dimer(r), DIMER)["energy"].item() for r in distances]
    with torch.no_grad():
        inner.potential.pair_table.zero_()
    base = [_evaluate(model, _dimer(r), DIMER)["energy"].item() for r in distances]
    expected = [ZBL.pair(r, 0, 2) for r in distances]
    assert expected[0] > 1e-3 and expected[1] == 0.0
    np.testing.assert_allclose(
        np.subtract(energies, base), expected, rtol=1e-10, atol=1e-12
    )


def _evaluate(
    model: torch.nn.Module, coord: np.ndarray, atype: np.ndarray = ATYPE
) -> dict[str, torch.Tensor]:
    """Evaluate one open-boundary frame on the backend device."""
    return forward_graph(
        model,
        torch.tensor(
            coord[None], dtype=torch.float64, device=default_device()
        ).requires_grad_(True),
        torch.tensor(atype[None], dtype=torch.int64, device=default_device()),
        box=None,
    )


def _set_edge(model: torch.nn.Module, type_i: int, type_j: int, edge: float) -> None:
    """Set the data edge of a type pair of the learned child of a bridged model."""
    edges = model.atomic_model.models[0].descriptor.contact_clamp.edges
    with torch.no_grad():
        edges[type_i, type_j] = edges[type_j, type_i] = edge


def _learned_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """State of the learned child of a bridged model, without its contact edges.

    A learned model without a contact clamp has no edges to load.
    """
    return {
        name: value
        for name, value in model.atomic_model.models[0].state_dict().items()
        if "contact_clamp" not in name
    }


@pytest.mark.parametrize(
    ("methods", "native_spin"),
    [
        (("none", "zbl"), False),
        (("zbl", "none"), True),
        (("zbl", "zbl"), True),
    ],
)
def test_multitask_shared_descriptor(
    methods: tuple[str, str], native_spin: bool
) -> None:
    heads = {
        key: {**ZBL_CONFIG, "descriptor": "rep", "bridging_method": method}
        for key, method in zip(("first", "second"), methods, strict=True)
    }
    for head in heads.values():
        if head["bridging_method"] == "zbl":
            head["bridging_support"] = 1
    if native_spin:
        heads = {key: _native_spin(head) for key, head in heads.items()}
    evaluate = _evaluate_spin if native_spin else _evaluate
    config, links = preprocess_shared_params(
        {"shared_dict": {"rep": PLAIN_CONFIG["descriptor"]}, "model_dict": heads}
    )
    models = {key: build(params) for key, params in config["model_dict"].items()}
    references = {key: build(params) for key, params in config["model_dict"].items()}
    for seed, (key, model) in enumerate(models.items(), start=11):
        perturb_weights(model, seed=seed)
        references[key].load_state_dict(model.state_dict())
    # The first link supplies the weights. Each task retains its own
    # fitting parameters and contact history.
    owner = dict(references["first"].get_descriptor().named_parameters())
    with torch.no_grad():
        for name, param in references["second"].get_descriptor().named_parameters():
            param.copy_(owner[name])

    wrapper = TaskModels(models)
    wrapper.share_params(links, {"first": 0.5, "second": 0.5})
    for key, method in zip(("first", "second"), methods, strict=True):
        learned, potential = models[key].atomic_model.fused_decomposition()
        assert (potential is not None) == (method == "zbl")
        assert (learned.descriptor.contact_clamp is not None) == (method == "zbl")
    assert set(models["first"].get_fitting_net().parameters()).isdisjoint(
        models["second"].get_fitting_net().parameters()
    )

    first, second = (model.get_descriptor() for model in models.values())
    assert first is not second
    shared = dict(first.named_parameters())
    assert shared and all(p is shared[name] for name, p in second.named_parameters())

    for key, distance in zip(heads, (0.4, 0.65), strict=True):
        ref = references[key]
        outputs = evaluate(models[key], _cluster(distance))
        expected = evaluate(ref, _cluster(distance))
        for field in ("energy", "force"):
            torch.testing.assert_close(outputs[field], expected[field])
        outputs["energy"].sum().backward()
        expected["energy"].sum().backward()

    ref_grads = [
        dict(m.get_descriptor().named_parameters()) for m in references.values()
    ]
    for name, p in shared.items():
        grads = [params[name].grad for params in ref_grads]
        if all(g is None for g in grads):
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, sum(g for g in grads if g is not None))

    if methods == ("zbl", "zbl"):
        clamp_a, clamp_b = first.contact_clamp, second.contact_clamp
        assert clamp_a is not clamp_b
        contacts_a, edges_a = clamp_a.contacts.clone(), clamp_a.edges.clone()
        contacts_b, edges_b = clamp_b.contacts.clone(), clamp_b.edges.clone()
        evaluate(models["first"], _cluster(0.2))
        assert not torch.equal(clamp_a.contacts, contacts_a)
        assert not torch.equal(clamp_a.edges, edges_a)
        torch.testing.assert_close(clamp_b.contacts, contacts_b, atol=0, rtol=0)
        torch.testing.assert_close(clamp_b.edges, edges_b, atol=0, rtol=0)


def test_linear_descriptor_selection() -> None:
    config = expand_bridging_method(copy.deepcopy(ZBL_CONFIG))
    config["models"].reverse()
    model = build(config)
    assert model.get_descriptor() is model.atomic_model.models[1].descriptor

    config["models"][0] = copy.deepcopy(config["models"][1])
    with pytest.raises(ValueError, match="ambiguous"):
        build(config).get_descriptor()


class TestDPA4CZBLBridging:
    @classmethod
    def setup_class(cls) -> None:
        cls.model = build(copy.deepcopy(ZBL_CONFIG)).eval()
        perturb_weights(cls.model)
        cls.learned = cls.model.atomic_model.models[0]
        cls.plain = build(copy.deepcopy(PLAIN_CONFIG)).eval()
        cls.plain.atomic_model.load_state_dict(_learned_state(cls.model))

    def test_builder_composes_a_graph_route_linear_model(self) -> None:
        assert type(self.model) is LinearEnergyModel
        learned, potential = self.model.atomic_model.fused_decomposition()
        assert learned is self.learned
        assert potential is self.model.atomic_model.models[1].potential
        # The composition derives the clamp of the descriptor from its own
        # option, and the analytical term ends at the default fraction of the
        # covalent bond length of every pair.
        assert learned.descriptor.contact_clamp.inner == CLAMP
        assert potential.truncation == DEFAULT_TRUNCATION
        assert not model_uses_bounded_neighbors(self.model)
        assert not self.model.atomic_model.has_message_passing_across_ranks()

        edges = self.learned.descriptor.contact_clamp.edges
        expected = RADII[:, None] + RADII[None, :]
        np.testing.assert_allclose(
            edges[:3, :3].cpu().numpy(), expected, rtol=0.0, atol=1e-12
        )
        # The padding type keeps its fixed edge.
        assert torch.all(edges[3] == 1.0) and torch.all(edges[:, 3] == 1.0)

    def test_frozen_pair_interacts_through_zbl_alone(self) -> None:
        """A pair at or below ``a e`` is read at one separation by the learned part.

        The learned energy of the dimer is the energy of the composition less
        the analytical term. It is the same for every separation in the frozen
        zone, while the learned model without the clamp still sees the pair.
        """
        distance = 0.8
        assert distance <= float(RADII[0] + RADII[2]) * CLAMP
        reference = _dimer(0.1)
        learned = _evaluate(self.model, reference, DIMER)["energy"].item() - (
            ZBL.total(reference, DIMER)
        )
        coord = _dimer(distance)
        energy = _evaluate(self.model, coord, DIMER)["energy"].item()
        assert energy - ZBL.total(coord, DIMER) == pytest.approx(learned, abs=1e-10)
        # The learned model without the clamp must read the pair differently, or
        # the comparison is vacuous.
        plain = _evaluate(self.plain, coord, DIMER)["energy"].item()
        assert abs(plain - learned) > 1e-3

    def test_frozen_pair_feels_the_analytical_force_only(self) -> None:
        """Below ``a e`` the learned energy is flat along the bond."""
        distance, step = 0.4, 1e-5
        force = _evaluate(self.model, _dimer(distance), DIMER)["force"][0]
        slope = (ZBL.pair(distance + step, 0, 2) - ZBL.pair(distance - step, 0, 2)) / (
            2 * step
        )
        np.testing.assert_allclose(
            force.detach().cpu().numpy() @ DIRECTION,
            [slope, -slope],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_free_and_truncated_regions(self) -> None:
        """The analytical contribution ends after the clamp has reached the identity."""
        edge = float(RADII[0] + RADII[2])
        inside = edge + 0.01
        outside = 1.05 * DEFAULT_TRUNCATION * edge
        assert ZBL.pair(inside, 0, 2) > 1e-3
        assert ZBL.pair(outside, 0, 2) == 0.0
        for distance in (inside, outside):
            coord = _cluster(distance)
            energy = _evaluate(self.model, coord)["energy"].item()
            plain = _evaluate(self.plain, coord)["energy"].item()
            assert energy == pytest.approx(plain + ZBL.total(coord, ATYPE), abs=1e-10)

    def test_serialize_roundtrip(self) -> None:
        # The recorded edges belong to the model: moving one puts the pair in
        # the transition zone of its clamp, and the restored model keeps it.
        model = copy.deepcopy(self.model)
        _set_edge(model, 0, 2, 0.7)
        edges = model.atomic_model.models[0].descriptor.contact_clamp.edges
        coord = _cluster(0.65)
        data = model.serialize()
        assert data["type"] == "linear"
        restored = LinearEnergyModel.deserialize(data).eval()
        torch.testing.assert_close(
            _evaluate(restored, coord)["energy"],
            _evaluate(model, coord)["energy"],
            rtol=0.0,
            atol=0.0,
        )
        restored_edges = restored.atomic_model.models[0].descriptor.contact_clamp.edges
        torch.testing.assert_close(restored_edges, edges, rtol=0.0, atol=0.0)

    def test_isolated_atoms_keep_the_vacuum_reference(self) -> None:
        """A preset bias keeps the learned child referencing the isolated atoms.

        The composition owns the output bias, and its preset reaches the
        learned child, whose fitting then still subtracts the network output
        of an atom without neighbors.
        """
        preset = {"energy": [-430.1, -13.6, -79.0]}
        isolated = np.zeros((1, 3))
        energies = []
        for base in (PLAIN_CONFIG, ZBL_CONFIG):
            config = copy.deepcopy(base)
            config["fitting_net"]["vacuum_ref"] = True
            config["preset_out_bias"] = preset
            model = build(config).eval()
            perturb_weights(model)
            fitting = model.atomic_model.fused_decomposition()[0].fitting_net
            assert fitting.vacuum_ref
            energies.append(
                forward_graph(
                    model,
                    torch.tensor(
                        isolated[None], dtype=torch.float64, device=default_device()
                    ),
                    torch.tensor([[0]], dtype=torch.int64, device=default_device()),
                    box=None,
                )["energy"].item()
            )
        # Neither model has computed its statistics, so the reference leaves
        # an isolated atom at the zero output bias, up to float64 roundoff
        # from the separately evaluated network and vacuum reference.
        np.testing.assert_allclose(
            energies, [0.0, 0.0], rtol=0.0, atol=8 * np.finfo(np.float64).eps
        )

    def test_declared_tensors_keep_the_adamw_route(self) -> None:
        """ZBL composition preserves the AdamW parameters of the descriptor."""

        def routed(model: torch.nn.Module, path: str) -> list[str]:
            roles = zip(
                dict(model.named_parameters()), parameter_roles(model), strict=True
            )
            names = [name for name, role in roles if role == "adamw"]
            assert names and all(
                name.startswith(f"{path}descriptor.") for name in names
            )
            return [name[len(path) :] for name in names]

        assert routed(self.model, "atomic_model.models.0.") == routed(
            self.plain, "atomic_model."
        )


@pytest.mark.parametrize("blocks", [1, 2])
def test_force_matches_finite_difference(blocks: int) -> None:
    """Differentiate the frozen, transition and free regions of the O-He contact."""
    config = copy.deepcopy(ZBL_CONFIG)
    if blocks == 2:
        config["descriptor"].update(rcut=[4.0, 3.5], n_blocks=2)
    model = build(config).eval()
    perturb_weights(model)
    distances = (0.3, 0.95, 1.1, 1.25) if blocks == 1 else (0.5, 0.95, 1.15)
    coord = torch.as_tensor(
        np.stack([_cluster(r) for r in distances]), device=default_device()
    )
    atype = torch.as_tensor(ATYPE, device=default_device())
    force = forward_graph(model, coord, atype.expand(len(coord), -1))["force"]
    # Group positive and negative displacements of every atom and axis by frame.
    step = 1.0e-5
    shifts = torch.eye(len(atype) * 3, dtype=coord.dtype, device=default_device())
    shifts = step * shifts.reshape(-1, len(atype), 3)
    shifted = (coord[:, None] + torch.cat((shifts, -shifts))).reshape(-1, len(atype), 3)
    energy = forward_graph(
        model, shifted, atype.expand(len(shifted), -1), request=frozenset({"energy"})
    )["energy"].reshape(len(coord), 2, len(atype), 3)
    expected = (energy[:, 1] - energy[:, 0]) / (2.0 * step)
    assert force.detach().cpu().numpy() == pytest.approx(
        expected.detach().cpu().numpy(), rel=1e-6, abs=1e-6
    )


def _native_spin(base: dict) -> dict:
    """The same configuration with a magnetic moment on every type."""
    return {
        **copy.deepcopy(base),
        "spin": {"scheme": "native", "use_spin": [True] * len(TYPE_MAP)},
    }


def _evaluate_spin(
    model: torch.nn.Module, coord: np.ndarray
) -> dict[str, torch.Tensor]:
    """Evaluate one open-boundary frame of a native-spin model."""
    return forward_graph(
        model,
        torch.tensor(
            coord[None], dtype=torch.float64, device=default_device()
        ).requires_grad_(True),
        torch.tensor(ATYPE[None], dtype=torch.int64, device=default_device()),
        spin=torch.tensor(SPIN[None], dtype=torch.float64, device=default_device()),
        box=None,
    )


class TestDPA4CZBLBridgingWithNativeSpin:
    """Native spin and ZBL bridging compose on a DPA4C model.

    The analytical term is a function of the separation alone: it adds its
    energy and its force to the spin-conditioned model and leaves the magnetic
    force untouched.
    """

    def setup_method(self) -> None:
        self.model = build(_native_spin(ZBL_CONFIG)).eval()
        perturb_weights(self.model)
        self.plain = build(_native_spin(PLAIN_CONFIG)).eval()
        self.plain.atomic_model.load_state_dict(_learned_state(self.model))
        # The oxygen-helium pair is read as it is from its data edge on, so a
        # dimer of 0.7 Å is a pair that the analytical term acts on strongly
        # and the clamp leaves alone.
        _set_edge(self.model, 0, 2, 0.6)

    def test_the_analytical_term_leaves_the_magnetic_force_alone(self) -> None:
        coord = _cluster(0.7)
        bridged = _evaluate_spin(self.model, coord)
        plain = _evaluate_spin(self.plain, coord)
        assert bridged["energy"].item() == pytest.approx(
            plain["energy"].item() + ZBL.total(coord, ATYPE), abs=1e-10
        )
        assert plain["force_mag"].abs().max() > 1e-8
        torch.testing.assert_close(
            bridged["force_mag"], plain["force_mag"], rtol=0.0, atol=0.0
        )
        # The analytical force must reach the atoms, or the comparison above
        # holds for a term that does nothing.
        assert (bridged["force"] - plain["force"]).abs().max().item() > 1e-3


# The default CUDA build covers the degree-three preset at 64 channels.
# The extended build and CPU use the 16-channel custom profile.
_PRESET = pytest.param(
    64,
    marks=(
        pytest.mark.cuda_default_ci,
        pytest.mark.skipif(not is_nvidia(default_device()), reason="CUDA preset"),
    ),
)
_COMPRESSION = pytest.mark.parametrize("channels", [16, _PRESET], scope="class")
_CANONICAL = pytest.mark.parametrize(
    "channels", [pytest.param(16, marks=pytest.mark.cuda_ci), _PRESET], scope="class"
)


def _compressed_config(bridged: bool, channels: int) -> dict:
    """A float32 DPA4C model with a fixed degree-three scan width."""
    if channels == 16 and is_nvidia(default_device()) and not all_shapes_available():
        pytest.skip("The custom width requires DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON")
    config = compressed_dpa4c(channels=channels)
    config["type_map"] = ["O", "H"]
    config["descriptor"].update(lmax=3, radial_modes=2)
    if bridged:
        config.update(bridging_method="zbl", bridging_clamp=CLAMP)
    return config


@_COMPRESSION
def test_compression_keeps_the_default_charge_state(
    monkeypatch: pytest.MonkeyPatch, channels: int
) -> None:
    """A bridged model reports the charge state its compressed tables hold.

    Compression folds the default condition of the learned model into its
    tables, after which the model reads no condition input. The composition
    still reports that default, which an archive of it serves when a caller
    names no condition.
    """
    config = _compressed_config(True, channels)
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    model = build(config).to(default_device()).eval()
    model.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
    assert model.get_dim_chg_spin() == 0
    assert model.get_default_chg_spin() == [0.0, 1.0]
    coord = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]], device=default_device())
    types = torch.tensor([[0, 1]], device=default_device())
    frames = coord.repeat(2, 1, 1), types.repeat(2, 1)
    state = torch.tensor([0, 1], device=default_device())
    expected = forward_graph(model, *frames)
    torch.testing.assert_close(
        forward_graph(model, *frames, charge_spin=state), expected
    )
    for pairs in ([[0, 1], [0, 2]], [1e-12, 1]):
        conflict = torch.tensor(pairs, dtype=torch.float64, device=default_device())
        with pytest.raises(ValueError, match="folded"):
            forward_graph(model, *frames, charge_spin=conflict)

    # A shared pair must cover each batch of a residual fit.
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "2")
    sample = {
        "coord": frames[0].cpu().numpy(),
        "atype": frames[1].cpu().numpy(),
        "natoms": np.array([[2, 2, 1, 1]] * 2),
        "energy": expected["energy"].detach().cpu().numpy(),
        "find_energy": True,
        "charge_spin": np.array([[0, 1]]),
    }
    model.change_out_bias([sample])
    before = model.get_out_bias().clone()
    sample["charge_spin"] = np.array([[0, 1], [0, 2]])
    with pytest.raises(ValueError, match="folded"):
        model.change_out_bias([sample])
    torch.testing.assert_close(model.get_out_bias(), before, atol=0, rtol=0)


@_COMPRESSION
def test_compression_preserves_isolated_electronic_states(channels: int) -> None:
    """Shared tables use the molecular state after evaluating isolated references."""
    config = _compressed_config(False, channels)
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[2.0, 3.0])
    config["fitting_net"]["vacuum_ref"] = True
    config["preset_out_bias"] = {
        "energy": {"O": 0.1, "H": -0.2},
        "@charge_spin": [[0, 1], [0, 1]],
    }
    learned = build(config).to(default_device()).eval().atomic_model
    with torch.no_grad():
        learned.descriptor.charge_spin_embedding.network.layers[-1].w.fill_(0.2)
    model = LinearEnergyModel([learned, learned], type_map=["O", "H"], weights="sum")
    model.to(default_device()).eval()
    coord = torch.tensor([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]], device=default_device())
    types = torch.tensor([[0, 1]], device=default_device())
    expected = forward_graph(model, coord, types)["energy"]
    model.enable_compression()
    torch.testing.assert_close(
        forward_graph(model, coord, types)["energy"], expected, atol=1e-5, rtol=0
    )


class TestCompressedDPA4CZBLBridging:
    """A bridged compressed model keeps the fused and the canonical routes."""

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def _prepare(cls, channels: int) -> None:
        # The data edge of the clamp follows the sample, so that its edges
        # populate the frozen zone, the transition zone and the plain zone of
        # the clamp alike, and the end radius of the analytical term lies
        # inside the sample as well.
        plain = build(_compressed_config(False, channels)).to(default_device()).eval()
        cls.inputs = graph_example(
            plain,
            nframes=2,
            nloc=9,
            dtype=torch.float32,
            device=default_device(),
        )
        edge_vec, edge_mask = cls.inputs.graph.edge_vec, cls.inputs.graph.edge_mask
        length = edge_vec[edge_mask].norm(dim=-1)
        edge = float(torch.quantile(length, 0.5))
        cls.model = (
            build(_compressed_config(True, channels)).to(default_device()).eval()
        )
        perturb_weights(cls.model)
        descriptor = cls.model.atomic_model.models[0].descriptor
        assert descriptor.channels == channels
        with torch.no_grad():
            descriptor.contact_clamp.edges[:2, :2] = edge
            bias = cls.model.atomic_model.models[1].out_bias
            bias[0, :, 0] = bias.new_tensor([2.0, 3.0])
        cls.model.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
        lower = CLAMP * edge
        assert ((length > lower) & (length < edge)).sum() > 4
        assert (length <= lower).any() and (length >= edge).any()
        end = cls.model.atomic_model.models[1].potential.pair_table[:, 8]
        assert (length < float(end[:2].max())).any()

    def _autograd_lower(
        self, monkeypatch: pytest.MonkeyPatch, inputs: GraphInputs
    ) -> dict[str, torch.Tensor]:
        from deepmd.execution.binding import outputs as forward

        with monkeypatch.context() as patch:
            patch.setattr(forward, "fused_energy_force_enabled", lambda: False)
            return evaluate_graph_outputs(self.model, inputs, do_atomic_virial=True)

    @pytest.mark.parametrize(
        "channels",
        [pytest.param(16, marks=pytest.mark.native_ci), _PRESET],
        scope="class",
    )
    @pytest.mark.skipif(
        not ef_op_available(),
        reason="the fused DPA4C energy-force operators are required",
    )
    @pytest.mark.parametrize("ghosts", [0, 3])
    def test_fused_route_matches_the_autograd_composition(
        self,
        monkeypatch: pytest.MonkeyPatch,
        ghosts: int,
    ) -> None:
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        graph = dataclasses.replace(
            self.inputs.graph, n_local=self.inputs.graph.n_node - ghosts
        )
        inputs = self.inputs._replace(graph=graph)
        reference = self._autograd_lower(monkeypatch, inputs)
        learned, pair = self.model.atomic_model.models
        dp, zbl = (
            term.forward_common_atomic_graph(graph, inputs.atype)["energy"]
            for term in (learned, pair)
        )
        offset = pair.out_bias[0, inputs.atype] * reference["mask"][:, None]
        assert (zbl - offset).sum().item() > 1.0
        torch.testing.assert_close(reference["energy"], dp + zbl, atol=2e-4, rtol=2e-4)

        with patch.object(
            readout,
            "dpa4c_graph_compress_energy_force",
            wraps=readout.dpa4c_graph_compress_energy_force,
        ) as operator:
            fused = evaluate_graph_outputs(self.model, inputs, do_atomic_virial=True)
            operator.assert_called_once()
        for key in (
            "energy",
            "energy_redu",
            "energy_derv_r",
            "energy_derv_c",
            "energy_derv_c_redu",
        ):
            torch.testing.assert_close(
                fused[key].double(),
                reference[key].double(),
                atol=2e-4,
                rtol=2e-4,
            )

    @_CANONICAL
    @pytest.mark.skipif(
        not is_nvidia(default_device()),
        reason="the compact canonical route is CUDA only",
    )
    @pytest.mark.parametrize("tile", ["0", "4"])
    def test_canonical_route_matches_the_autograd_composition(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tile: str,
    ) -> None:
        monkeypatch.setenv("DP_NODE_TILE", tile)
        reference = self._autograd_lower(monkeypatch, self.inputs)
        graph = canonical_graph_from_neighbor_graph(self.inputs.graph)
        learned, pair = self.model.atomic_model.fused_decomposition()
        bias = fused_atom_bias(self.model.atomic_model, learned)
        name = "dpa4c_canonical_compress_energy_force"
        operator = getattr(torch.ops.deepmd, name)
        with patch.object(torch.ops.deepmd, name, wraps=operator) as invoke:
            values = dpa4c_canonical_compress_energy_force(
                learned.descriptor,
                learned.fitting_net,
                graph,
                self.inputs.atype,
                bias,
                pair_table=pair.pair_table,
            )
        names = (
            "energy",
            "atom_energy",
            "force",
            "virial",
            "atom_virial",
            "force_mag",
            "mask",
        )
        canonical = dict(zip(names, values, strict=True))
        invoke.assert_called_once()
        fields = [arg.name for arg in operator.default._schema.arguments]
        assert invoke.call_args.args[fields.index("tile")] == int(tile)
        assert invoke.call_args.args[fields.index("pair_table")].numel() > 0
        # The repulsive energy can dominate the total and conceal a learned-term error.
        learned_only = dpa4c_canonical_compress_energy_force(
            learned.descriptor,
            learned.fitting_net,
            graph,
            self.inputs.atype,
            fused_atom_bias(learned, learned),
        )
        expected = learned.forward_common_atomic_graph(
            self.inputs.graph, self.inputs.atype
        )
        torch.testing.assert_close(
            learned_only[1], expected["energy"].double(), atol=8e-6, rtol=1e-4
        )
        torch.testing.assert_close(canonical["mask"], reference["mask"].int())
        assert_graph_outputs(
            canonical, reference, compact=True, atomic=True, atol=2e-4, rtol=2e-4
        )

    @_CANONICAL
    @pytest.mark.skipif(
        not is_nvidia(default_device()),
        reason="the compact canonical route is CUDA only",
    )
    def test_automatic_compact_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The automatic short-range package retains the clamp, ZBL and biases."""
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        path = tmp_path / "bridged.pt2"
        request = execution.Request(outputs=ENERGY_OUTPUTS)
        target = execution.Target(default_device())
        artifact = deploy.freeze(self.model, path, entries=((request, target),))
        assert all(entry.operator == "dpa4c_frames" for entry in artifact.info.entries)
        coord, types, box = sample_geometry(
            self.model, nframes=2, nloc=9, dtype=torch.float32, device=default_device()
        )
        frames = AtomicFrames(
            coord.double(), types, pbc=True, cell=box.double().reshape(2, 3, 3)
        )
        with infer.open_session(path) as session:
            deployed = session.prepare(outputs=ENERGY_OUTPUTS)(frames)

        # A whole frame owns all rows. The same sample also exercises halo
        # ownership in the compact graph and fused kernel checks.
        graph = dataclasses.replace(self.inputs.graph, n_local=self.inputs.graph.n_node)
        reference = self._autograd_lower(monkeypatch, self.inputs._replace(graph=graph))
        for name, field in (
            ("energy", "energy_redu"),
            ("atom_energy", "energy"),
            ("force", "energy_derv_r"),
            ("virial", "energy_derv_c_redu"),
            ("atom_virial", "energy_derv_c"),
        ):
            torch.testing.assert_close(
                deployed[name].double(),
                reference[field].double().reshape_as(deployed[name]),
                rtol=2e-4,
                atol=2e-4,
            )

    @_COMPRESSION
    def test_compressed_model_exports_like_its_learned_part(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        bound = execution.bind(
            self.model,
            execution.Request(ENERGY_OUTPUTS),
            execution.Target(default_device()),
        )
        assert (bound.kernel is not None) is is_nvidia(default_device())
        assert self.model.atomic_model.graph_edge_dtype() == "float32"
        assert not self.model.atomic_model.has_message_passing_across_ranks()
        args = self.inputs.tensor_args(magnetic=False)
        traced = trace_graph(self.model, self.inputs, do_atomic_virial=True)
        program = torch.export.export(
            traced,
            args,
            dynamic_shapes=graph_shapes(self.inputs),
            strict=False,
            prefer_deferred_runtime_asserts_over_guards=True,
        )
        result = program.module()(*args)
        reference = self._autograd_lower(monkeypatch, self.inputs)
        assert_graph_outputs(result, reference, atomic=True, atol=2e-4, rtol=2e-4)


@_COMPRESSION
def test_fp64_inner_potential_preserves_double_precision_edges(
    monkeypatch: pytest.MonkeyPatch, channels: int
) -> None:
    """An FP64 analytical term declines FP32 fused/canonical paths and keeps FP64 accuracy."""
    from deepmd.dpmodel.composition.terms.inner_potential import (
        InnerPotentialAtomicModel,
    )
    from deepmd.execution.binding import outputs as forward
    from deepmd.execution.geometry.batch import (
        build_batch_graph,
    )

    monkeypatch.setenv("DP_CUDA_INFER", "2")
    types = ["O", "H"]
    learned = build(_compressed_config(False, channels)).to(default_device()).eval()
    learned.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
    rcut = learned.get_rcut()
    inner = InnerPotentialAtomicModel(
        type_map=types, rcut=rcut, precision="float64"
    ).to(default_device())
    standalone = (
        LinearEnergyModel([inner], type_map=types, weights="sum")
        .to(default_device())
        .eval()
    )
    assert (
        execution.bind(
            standalone,
            execution.Request(ENERGY_OUTPUTS),
            execution.Target(default_device()),
        ).kernel
        is None
    )
    assert standalone.atomic_model.graph_edge_dtype() == "float64"

    mixed = (
        LinearEnergyModel([learned.atomic_model, inner], type_map=types, weights="sum")
        .to(default_device())
        .eval()
    )
    assert mixed.atomic_model.fused_decomposition() == (
        learned.atomic_model,
        inner.potential,
    )
    assert mixed.atomic_model.graph_edge_dtype() == "float64"
    assert (
        execution.bind(
            mixed, execution.Request(ENERGY_OUTPUTS), execution.Target(default_device())
        ).kernel
        is None
    )

    # A non-binary-representable close contact distinguishes FP64 edges from FP32.
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.6, 0.1234567890123, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    batch = build_batch_graph(mixed, "dense", coord, atype, None, None, with_csr=True)
    inputs = GraphInputs.from_batch(
        mixed, batch, coord, fparam=None, aparam=None, charge_spin=None, spin=None
    )
    assert inputs.graph.edge_vec.dtype == torch.float64
    total = evaluate_graph_outputs(mixed, inputs, do_atomic_virial=True)
    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(forward, "fused_energy_force_enabled", lambda: False)
        base = evaluate_graph_outputs(learned, inputs, do_atomic_virial=True)
    pair_energy = (total["energy_redu"] - base["energy_redu"]).item()
    pair_force = (total["energy_derv_r"] - base["energy_derv_r"]).detach().cpu().numpy()

    vec = np.array([0.6, 0.1234567890123, 0.0], dtype=np.float64)
    dist = float(np.linalg.norm(vec))
    ref = ZBLReference(types, DEFAULT_TRUNCATION)
    expected_energy = ref.pair(dist, 0, 1)
    assert pair_energy == pytest.approx(expected_energy, rel=1e-11, abs=1e-11)
    # Centered difference in FP64 checks the analytical pair force independently.
    step = 1e-6
    slope = (ref.pair(dist + step, 0, 1) - ref.pair(dist - step, 0, 1)) / (2 * step)
    expected_force_on_1 = -slope * (vec / dist)
    np.testing.assert_allclose(
        pair_force[1, 0], expected_force_on_1, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        pair_force[0, 0], -expected_force_on_1, rtol=1e-8, atol=1e-8
    )

    # Casting a float32 pair table buffer to float64 also declines FP32 paths.
    cast_inner = (
        InnerPotentialAtomicModel(type_map=types, rcut=rcut, precision="float32")
        .to(device=default_device(), dtype=torch.float64)
        .eval()
    )
    assert cast_inner.graph_edge_dtype() == "float64"
    assert not cast_inner.supports_canonical_graph()
    cast_mixed = (
        LinearEnergyModel(
            [learned.atomic_model, cast_inner], type_map=types, weights="sum"
        )
        .to(default_device())
        .eval()
    )
    cast_total = evaluate_graph_outputs(cast_mixed, inputs, do_atomic_virial=True)
    assert torch.isfinite(cast_total["energy_redu"]).all()

    if is_nvidia(default_device()):
        multiblock = _compressed_config(False, channels)
        multiblock["descriptor"]["n_blocks"] = 2
        mb_learned = build(multiblock).to(default_device()).eval()
        mb_learned.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
        mb_mixed = (
            LinearEnergyModel(
                [mb_learned.atomic_model, inner], type_map=types, weights="sum"
            )
            .to(default_device())
            .eval()
        )
        monkeypatch.setenv("DP_CUDA_INFER", "2")
        request = execution.Request(ENERGY_OUTPUTS)
        target = execution.Target(default_device())
        assert execution.bind(mb_learned, request, target).kernel is not None
        assert execution.bind(mb_mixed, request, target).kernel is None
        assert mb_mixed.atomic_model.graph_edge_dtype() == "float64"
