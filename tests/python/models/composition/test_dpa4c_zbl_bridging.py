# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test the learned and analytical contributions to DPA4C bridging.

Each DPA4C block uses the clamped separation for its envelope. The radial
input stays constant up to the inner threshold and smoothly returns to the
true separation at the data edge. Bond directions and the analytical term
use the original geometry.
"""

import copy
import dataclasses
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.config.bridging import (
    expand_bridging_method,
)
from deepmd.config.multi_task import (
    preprocess_shared_params,
)
from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.short_range import (
    DEFAULT_TRUNCATION,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    LinearEnergyModel,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    all_shapes_available,
    ef_op_available,
)
from deepmd.execution.neighbor.canonical_graph import (
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.programs.contract import (
    CanonicalInputs,
)
from deepmd.execution.programs.metadata import (
    Communication,
    communication,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.export.snapshot import (
    resolve_export,
)
from deepmd.train.update.hybrid_muon import (
    parameter_roles,
)

from ....cases.models.dpa4c import _compressed_config as compressed_dpa4c
from ....cases.reference.zbl import (
    ZBLReference,
)
from ...export.export_helpers import (
    graph_example,
    graph_from_sample,
    trace_model,
)
from ...support.bridged import (
    perturb_weights,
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
    model = get_model(config).to(env.DEVICE).eval()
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
    return model(
        torch.tensor(
            coord[None], dtype=torch.float64, device=env.DEVICE
        ).requires_grad_(True),
        torch.tensor(atype[None], dtype=torch.int64, device=env.DEVICE),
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
    models = {key: get_model(params) for key, params in config["model_dict"].items()}
    references = {
        key: get_model(params) for key, params in config["model_dict"].items()
    }
    for seed, (key, model) in enumerate(models.items(), start=11):
        perturb_weights(model, seed=seed)
        references[key].load_state_dict(model.state_dict())
    # The first link supplies the weights. Each task retains its own
    # fitting parameters and contact history.
    owner = dict(references["first"].get_descriptor().named_parameters())
    with torch.no_grad():
        for name, param in references["second"].get_descriptor().named_parameters():
            param.copy_(owner[name])

    wrapper = ModelState(models)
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
    model = get_model(config)
    assert model.get_descriptor() is model.atomic_model.models[1].descriptor

    config["models"][0] = copy.deepcopy(config["models"][1])
    with pytest.raises(ValueError, match="ambiguous"):
        get_model(config).get_descriptor()


class TestDPA4CZBLBridging:
    @classmethod
    def setup_class(cls) -> None:
        cls.model = get_model(copy.deepcopy(ZBL_CONFIG)).eval()
        perturb_weights(cls.model)
        cls.learned = cls.model.atomic_model.models[0]
        cls.plain = get_model(copy.deepcopy(PLAIN_CONFIG)).eval()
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
        # DPA4C exchanges no node features, so bridging needs no with-comm
        # artifact.
        assert communication(self.model, "graph") is Communication.LOCAL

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
            model = get_model(config).eval()
            perturb_weights(model)
            fitting = model.atomic_model.fused_decomposition()[0].fitting_net
            assert fitting.vacuum_ref
            energies.append(
                model(
                    torch.tensor(
                        isolated[None], dtype=torch.float64, device=env.DEVICE
                    ),
                    torch.tensor([[0]], dtype=torch.int64, device=env.DEVICE),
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
    model = get_model(config).eval()
    perturb_weights(model)
    distances = (0.3, 0.95, 1.1, 1.25) if blocks == 1 else (0.5, 0.95, 1.15)
    coord = torch.as_tensor(
        np.stack([_cluster(r) for r in distances]), device=env.DEVICE
    )
    atype = torch.as_tensor(ATYPE, device=env.DEVICE)
    force = model(coord, atype.expand(len(coord), -1))["force"]
    # Group positive and negative displacements of every atom and axis by frame.
    step = 1.0e-5
    shifts = torch.eye(len(atype) * 3, dtype=coord.dtype, device=env.DEVICE)
    shifts = step * shifts.reshape(-1, len(atype), 3)
    shifted = (coord[:, None] + torch.cat((shifts, -shifts))).reshape(-1, len(atype), 3)
    energy = model(
        shifted, atype.expand(len(shifted), -1), request=frozenset({"energy"})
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
    return model(
        torch.tensor(
            coord[None], dtype=torch.float64, device=env.DEVICE
        ).requires_grad_(True),
        torch.tensor(ATYPE[None], dtype=torch.int64, device=env.DEVICE),
        torch.tensor(SPIN[None], dtype=torch.float64, device=env.DEVICE),
        box=None,
    )


class TestDPA4CZBLBridgingWithNativeSpin:
    """Native spin and ZBL bridging compose on a DPA4C model.

    The analytical term is a function of the separation alone: it adds its
    energy and its force to the spin-conditioned model and leaves the magnetic
    force untouched.
    """

    def setup_method(self) -> None:
        self.model = get_model(_native_spin(ZBL_CONFIG)).eval()
        perturb_weights(self.model)
        self.plain = get_model(_native_spin(PLAIN_CONFIG)).eval()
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
        torch.testing.assert_close(
            bridged["force_mag"], plain["force_mag"], rtol=0.0, atol=0.0
        )
        # The analytical force must reach the atoms, or the comparison above
        # holds for a term that does nothing.
        assert (bridged["force"] - plain["force"]).abs().max().item() > 1e-3


def _compressed_config(bridged: bool) -> dict:
    """A float32 DPA4C model the fused operators can serve."""
    # The degree-three CUDA scan has 64 channels in the preset build.
    # Exercise the smaller custom profile where it is compiled.
    channels = 64 if is_nvidia(env.DEVICE) and not all_shapes_available() else 16
    config = compressed_dpa4c(channels=channels)
    config["type_map"] = ["O", "H"]
    config["descriptor"].update(lmax=3, radial_modes=2)
    if bridged:
        config.update(bridging_method="zbl", bridging_clamp=CLAMP)
    return config


def test_compression_keeps_the_default_charge_state() -> None:
    """A bridged model reports the charge state its compressed tables hold.

    Compression folds the default condition of the learned model into its
    tables, after which the model reads no condition input. The composition
    still reports that default, which an archive of it serves when a caller
    names no condition.
    """
    config = _compressed_config(True)
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    model = get_model(config).eval()
    model.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
    assert model.get_dim_chg_spin() == 0
    assert model.get_default_chg_spin() == [0.0, 1.0]


class TestCompressedDPA4CZBLBridging:
    """A bridged compressed model keeps the fused and the canonical routes."""

    @classmethod
    def setup_class(cls) -> None:
        # The data edge of the clamp follows the sample, so that its edges
        # populate the frozen zone, the transition zone and the plain zone of
        # the clamp alike, and the end radius of the analytical term lies
        # inside the sample as well.
        plain = get_model(_compressed_config(False)).to(env.DEVICE).eval()
        sample = graph_example(
            plain,
            nframes=2,
            nloc=9,
            dtype=torch.float32,
            device=env.DEVICE,
        )
        cls.inputs = graph_from_sample(sample)
        edge_vec, edge_mask = cls.inputs.graph.edge_vec, cls.inputs.graph.edge_mask
        length = edge_vec[edge_mask].norm(dim=-1)
        edge = float(torch.quantile(length, 0.5))
        cls.model = get_model(_compressed_config(True)).to(env.DEVICE).eval()
        perturb_weights(cls.model)
        descriptor = cls.model.atomic_model.models[0].descriptor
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
        from deepmd.execution.bindings import (
            forward,
        )

        with monkeypatch.context() as patch:
            patch.setattr(forward, "fused_energy_force_enabled", lambda: False)
            return self.model.forward_common_lower_graph(inputs, do_atomic_virial=True)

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

        descriptor = learned.descriptor
        evaluate = descriptor.fused_energy_force_graph
        calls = []

        def record_fused(*args: Any, **kwargs: Any) -> Any:
            result = evaluate(*args, **kwargs)
            calls.append(result is not None)
            return result

        monkeypatch.setattr(descriptor, "fused_energy_force_graph", record_fused)
        fused = self.model.forward_common_lower_graph(inputs, do_atomic_virial=True)
        assert any(calls)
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

    @pytest.mark.skipif(
        not is_nvidia(env.DEVICE), reason="the compact canonical route is CUDA only"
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
        inputs = CanonicalInputs.from_graph(graph, atype=self.inputs.atype)
        name = "dpa4c_canonical_compress_energy_force"
        operator = getattr(torch.ops.deepmd, name)
        with patch.object(torch.ops.deepmd, name, wraps=operator) as invoke:
            canonical = self.model.forward_lower_canonical_graph(
                *inputs.tensor_args(), do_atomic_virial=True
            )
        invoke.assert_called_once()
        fields = [arg.name for arg in operator.default._schema.arguments]
        assert invoke.call_args.args[fields.index("tile")] == int(tile)
        assert invoke.call_args.args[fields.index("pair_table")].numel() > 0
        self._check_outputs(canonical, reference, compact=True)

    @staticmethod
    def _check_outputs(
        actual: dict[str, torch.Tensor],
        reference: dict[str, torch.Tensor],
        *,
        compact: bool = False,
    ) -> None:
        for key, reference_key in (
            ("atom_energy", "energy"),
            ("energy", "energy_redu"),
            ("force", "energy_derv_r"),
            ("atom_virial", "energy_derv_c"),
            ("virial", "energy_derv_c_redu"),
        ):
            expected = reference[reference_key]
            if key in ("force", "atom_virial", "virial"):
                expected = expected.squeeze(-2)
            if compact:
                if key != "atom_virial":
                    expected = expected.double()
                if key in ("atom_virial", "virial"):
                    expected = expected.unflatten(-1, (3, 3))
            torch.testing.assert_close(actual[key], expected, atol=2e-4, rtol=2e-4)

    def test_compressed_model_exports_like_its_learned_part(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data = {"model": self.model.serialize()}
        expected = "dpa_canonical" if is_nvidia(env.DEVICE) else "graph"
        assert resolve_export("model.pt2", data, "auto").lower_kind == expected
        lower = trace_model(
            data,
            lower_kind="graph",
            do_atomic_virial=True,
        )
        result = lower.program.module()(*self.inputs.tensor_args(magnetic=False))
        self._check_outputs(result, self._autograd_lower(monkeypatch, self.inputs))
        assert lower.metadata["graph_edge_dtype"] == "float32"
        assert lower.metadata["has_comm_artifact"] is False
