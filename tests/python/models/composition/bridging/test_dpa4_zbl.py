# SPDX-License-Identifier: LGPL-3.0-or-later
"""Clamped learned energies, analytical contact forces and training statistics."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    EnergyModel,
    LinearEnergyModel,
    NativeSpinEnergyModel,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_CLAMP,
    DEFAULT_TRUNCATION,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.bridging import (
    CLAMP,
    TRUNCATION,
    TYPE_MAP,
    ZBL_CONFIG,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa4 import (
    message_sensitive_descriptor,
)
from tests.cases.reference.physics.zbl import (
    ZBLReference,
)
from tests.python.models.composition.bridging.zbl_dimer import (
    periodic_zbl_dimer,
)

ZBL = ZBLReference(TYPE_MAP, TRUNCATION)
#: Data edges in Å of (Ni-Ni, Ni-O, O-O) with the fixed edge of the padding
#: type. They sit away from the covalent start, so a model that ignored the
#: recorded edges would read different separations.
EDGES = np.array([[1.0, 1.9, 1.0], [1.9, 1.5, 1.0], [1.0, 1.0, 1.0]])


def _close_pair_system() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Six atoms in a periodic cell, with a close Ni-Ni pair among ordinary ones."""
    generator = torch.Generator().manual_seed(GLOBAL_SEED + 2)
    nloc = 6
    cell = torch.rand([3, 3], dtype=torch.float64, generator=generator)
    cell = (cell + cell.T) + 6.0 * torch.eye(3)
    coord = 1.5 + 3.0 * torch.rand([nloc, 3], dtype=torch.float64, generator=generator)
    coord[1] = coord[0] + torch.tensor([0.95, 0.0, 0.0], dtype=torch.float64)
    atype = torch.tensor([[0, 0, 1, 0, 1, 1]], dtype=torch.int64)
    return coord.unsqueeze(0), atype, cell.reshape(1, 9)


def _dimer(separation: float) -> tuple[torch.Tensor, torch.Tensor]:
    """An Ni-O dimer along x in an open box, with shapes (1, 2, 3) and (1, 2)."""
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [separation, 0.0, 0.0]]], dtype=torch.float64
    )
    return coord, torch.tensor([[0, 1]], dtype=torch.int64)


def _set_edges(clamp: torch.nn.Module, edges: np.ndarray) -> None:
    """Overwrite the recorded data edges of a contact clamp in place."""
    with torch.no_grad():
        clamp.edges.copy_(torch.as_tensor(edges, dtype=clamp.edges.dtype))


def _make_sensitive_model(config: dict | None = None) -> torch.nn.Module:
    """Perturb zero residual projections so the learned energy responds to geometry."""
    model = build(copy.deepcopy(ZBL_CONFIG if config is None else config))
    learned = model.atomic_model.models[0]
    if isinstance(learned.descriptor, DescrptDPA4):
        learned.descriptor = message_sensitive_descriptor(learned.descriptor, seed=3)
    return model.to(torch.device("cpu")).eval()


def test_incomplete_contact_record(tmp_path: Path) -> None:
    """A complete checkpoint requires inference edges and training history."""
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )

    config = copy.deepcopy(ZBL_CONFIG)
    del config["bridging_clamp"], config["bridging_truncation"]
    state = TaskModels(build(copy.deepcopy(config)), model_params=config).state_dict()
    checkpoint = tmp_path / "model.pt"
    for field in ("edges", "contacts"):
        key = next(k for k in state if k.endswith(f".contact_clamp.{field}"))
        torch.save({"model": {k: v for k, v in state.items() if k != key}}, checkpoint)
        with pytest.raises(ValueError, match=rf"missing .*contact_clamp\.{field}"):
            infer.open_session(checkpoint)


class TestZBLBridgingTorch:
    @classmethod
    def setup_class(cls) -> None:
        cls.torch_model = _make_sensitive_model()
        cls.descriptor = cls.torch_model.atomic_model.models[0].descriptor
        _set_edges(cls.descriptor.contact_clamp, EDGES)
        cls.learned = EnergyModel(
            atomic_model_=copy.deepcopy(cls.torch_model.atomic_model.models[0])
        ).eval()
        cls.coord, cls.atype, cls.box = _close_pair_system()

    def _learned_energy(self, coord: torch.Tensor, atype: torch.Tensor) -> float:
        """Energy in eV of the learned model alone in an open box."""
        out = forward_graph(self.learned, coord, atype, box=None)
        return float(out["energy"].detach().reshape(-1)[0])

    @pytest.mark.parametrize("scope", ["descriptor", "model", "both"])
    def test_pair_exclusion_scope(self, scope: str) -> None:
        """Only a model-wide exclusion suppresses the analytical Ni-O pair."""
        config = copy.deepcopy(ZBL_CONFIG)
        if scope in ("descriptor", "both"):
            config["descriptor"]["exclude_types"] = [[0, 1]]
        if scope in ("model", "both"):
            config["pair_exclude_types"] = [[1, 0]]
        model = _make_sensitive_model(config)
        learned = EnergyModel(atomic_model_=model.atomic_model.models[0]).eval()
        coord, atype = _dimer(0.9)
        reference = ZBL.pair(0.9, 0, 1) if scope == "descriptor" else 0.0
        expt = forward_graph(model, coord, atype)
        # In all three scopes the Ni-O pair is excluded from the learned child,
        # so its baseline is the isolated-atom (edge-free) dimer energy.
        isolated = forward_graph(learned, *_dimer(10.0))["energy"].item()
        assert expt["energy"].item() - isolated == pytest.approx(reference, abs=1e-9)
        assert (expt["force"].abs().max().item() > 1.0) == (scope == "descriptor")

    def test_composition_is_learned_plus_truncated_zbl(self) -> None:
        """Subtract the clamped learned term to isolate open and periodic pair energies."""
        e_sum = forward_graph(self.torch_model, self.coord, self.atype)["energy"]
        e_learned = forward_graph(self.learned, self.coord, self.atype)["energy"]
        ref = ZBL.total(self.coord[0].numpy(), self.atype[0].numpy())
        assert ref > 1e-3
        np.testing.assert_allclose(
            float((e_sum - e_learned).sum().detach()), ref, rtol=1e-10, atol=1e-10
        )
        coord, atype, box, expected = periodic_zbl_dimer()
        xyz, types, cell = (torch.from_numpy(x) for x in (coord, atype, box))
        total = forward_graph(self.torch_model, xyz, types, box=cell)["energy"]
        learned = forward_graph(self.learned, xyz, types, box=cell)["energy"]
        np.testing.assert_allclose(
            (total - learned).item(), expected, rtol=1e-10, atol=1e-10
        )

    def test_a_dimer_below_the_freeze_reads_one_separation(self) -> None:
        """Up to a * e the descriptor reads (1 + a)e / 2. Only ZBL exerts force."""
        edge = float(EDGES[0, 1])
        freeze = CLAMP * edge
        frozen = [0.3, 0.6, 1.0, freeze]
        energies = [self._learned_energy(*_dimer(r)) for r in frozen]
        np.testing.assert_allclose(energies, energies[0], rtol=0.0, atol=1e-12)

        plain = copy.deepcopy(self.learned)
        plain.get_descriptor().contact_clamp = None
        bare = [forward_graph(plain, *_dimer(r))["energy"].item() for r in frozen]
        assert max(abs(e - bare[0]) for e in bare) > 1e-4
        ramp = [0.5 * (freeze + edge), edge]
        followed = [self._learned_energy(*_dimer(r)) for r in ramp]
        assert abs(followed[0] - followed[1]) > 1e-6

        # The analytical term is the only force along the bond in the frozen
        # zone; the learned model reads the same separation at every point.
        r, step = 0.6, 1.0e-5
        coord, atype = _dimer(r)
        force = forward_graph(self.torch_model, coord, atype, box=None)["force"]
        expected = -(ZBL.pair(r + step, 0, 1) - ZBL.pair(r - step, 0, 1)) / (2.0 * step)
        assert force[0, 1, 0].item() == pytest.approx(expected, rel=1e-6)

    def test_contacts_at_or_beyond_the_edge_read_unchanged(self) -> None:
        """With every contact at or beyond its edge the clamp is the identity.

        Lowering the edges below every contact of the fixture makes the learned
        energy equal that of the descriptor without a clamp, whereas the
        recorded edges, which put several contacts inside their transition
        zone, do not.
        """
        coord = self.coord
        atype = self.atype
        reference = self._learned_energy(coord, atype)
        isolated = copy.deepcopy(self.learned)
        clamp = isolated.get_descriptor().contact_clamp
        _set_edges(clamp, np.full_like(EDGES, 0.5))
        lowered = forward_graph(isolated, coord, atype)["energy"].item()
        isolated.get_descriptor().contact_clamp = None
        unclamped = forward_graph(isolated, coord, atype)["energy"].item()
        assert abs(reference - unclamped) > 1e-6
        assert lowered == pytest.approx(unclamped, abs=1e-12)

    def test_force_matches_finite_difference(self) -> None:
        """F = -dE/dx through the shared-edge-leaf summed autograd."""
        eps = 1e-5
        out = forward_graph(self.torch_model, self.coord, self.atype, box=self.box)
        force = out["force"].reshape(-1, 3)
        for atom, comp in ((1, 0), (2, 2)):  # close-pair atom + a far atom
            cp = self.coord.clone()
            cp[0, atom, comp] += eps
            ep = forward_graph(self.torch_model, cp, self.atype, box=self.box)["energy"]
            cm = self.coord.clone()
            cm[0, atom, comp] -= eps
            em = forward_graph(self.torch_model, cm, self.atype, box=self.box)["energy"]
            fd = -(ep - em).sum().item() / (2 * eps)
            np.testing.assert_allclose(
                force[atom, comp].item(), fd, rtol=1e-6, atol=1e-6
            )

    def test_plain_states_keep_recorded_contacts(self) -> None:
        """Plain weights contain no clamp data and must retain the target edges."""
        config = copy.deepcopy(ZBL_CONFIG)
        for key in ("bridging_method", "bridging_truncation", "bridging_clamp"):
            config.pop(key)
        state = build(config).atomic_model.state_dict()
        assert not any("contact_clamp" in key for key in state)
        version = "descriptor.version_tensor"
        for revision in (state[version], torch.full_like(state[version], 1.2)):
            learned = copy.deepcopy(self.torch_model.atomic_model.models[0])
            learned.load_state_dict({**state, version: revision})
            torch.testing.assert_close(
                learned.descriptor.contact_clamp.edges,
                self.descriptor.contact_clamp.edges,
                rtol=0.0,
                atol=0.0,
            )
            assert (
                float(learned.descriptor.version_tensor) == DescrptDPA4.LATEST_VERSION
            )

    def test_unbridged_record_before_the_clamp_loads(self) -> None:
        """An unbridged record with an empty window loads and adopts the latest."""
        config = {k: v for k, v in ZBL_CONFIG.items() if not k.startswith("bridging_")}
        record = build(config).get_descriptor().serialize()
        record["@version"] = 1.3
        record["config"].update(
            contact_clamp=None, inner_clamp_f_inner=None, inner_clamp_f_outer=None
        )
        restored = DescrptDPA4.deserialize(record)
        assert restored.contact_clamp is None
        assert restored.version == DescrptDPA4.LATEST_VERSION

    def test_serialize_roundtrip(self) -> None:
        """The wire form keeps the recorded edges, the clamp and the truncation."""
        data = self.torch_model.serialize()
        # A portable composition stores the flat "linear" model type.
        assert data["type"] == "linear"
        m2 = BaseModel.deserialize(data).to(torch.device("cpu")).eval()
        assert type(m2) is LinearEnergyModel
        restored, original = (
            m.atomic_model.models[0].descriptor.contact_clamp
            for m in (m2, self.torch_model)
        )
        assert restored.inner == CLAMP
        torch.testing.assert_close(restored.edges, original.edges, rtol=0.0, atol=0.0)
        assert not np.array_equal(
            restored.edges.cpu().numpy(), ContactClamp.initial_edges(TYPE_MAP)
        )
        assert m2.atomic_model.models[1].potential.truncation == TRUNCATION
        out = forward_graph(self.torch_model, self.coord, self.atype, box=self.box)
        out2 = forward_graph(m2, self.coord, self.atype, box=self.box)
        torch.testing.assert_close(
            out["energy"], out2["energy"], rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize("support", [1, 3])
    def test_training_records_the_contacts(self, support: int) -> None:
        """A single frame lowers edges before evaluation only at support one."""
        from deepmd.dpmodel.neighbor.environment.contact_clamp import (
            ContactClamp as ContactClampPT,
        )

        model = copy.deepcopy(self.torch_model)
        descriptor = model.atomic_model.models[0].descriptor
        descriptor.contact_clamp = ContactClampPT(
            TYPE_MAP, inner=CLAMP, support=support
        )
        clamp = descriptor.contact_clamp
        initial = ContactClamp.initial_edges(TYPE_MAP)

        # an Ni-Ni contact at 0.9 Å and two Ni-O contacts, and no oxygen pair
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.4, 1.5, 0.2]]],
            dtype=torch.float64,
        )
        atype = torch.tensor([[0, 0, 1]], dtype=torch.int64)
        points = coord[0].numpy()
        expected = initial.copy()
        if support == 1:
            expected[0, 0] = 0.9
            expected[0, 1] = expected[1, 0] = min(
                np.linalg.norm(points[i] - points[2]) for i in (0, 1)
            )

        def energy(frame: torch.Tensor = coord) -> float:
            out = forward_graph(model, frame, atype, box=None)
            return float(out["energy"].detach().reshape(-1)[0])

        # at its initial edges the geometry lies inside the clamp
        model.eval()
        clamped = energy()
        plain = copy.deepcopy(model)
        plain.get_descriptor().contact_clamp = None
        unclamped = forward_graph(plain, coord, atype)["energy"].item()
        assert abs(clamped - unclamped) > 1e-6

        model.train()
        trained = energy()
        np.testing.assert_allclose(
            clamp.edges.cpu().numpy(), expected, rtol=0.0, atol=1e-12
        )
        model.eval()
        assert energy() == pytest.approx(trained, abs=1e-12)
        if support > 1:
            assert trained == pytest.approx(clamped, abs=1e-12)
            return
        # the batch now sits at its edges
        assert trained == pytest.approx(unclamped, abs=1e-12)
        # looser contacts leave the running minimum where it was
        model.train()
        energy(2.0 * coord)
        np.testing.assert_allclose(
            clamp.edges.cpu().numpy(), expected, rtol=0.0, atol=1e-12
        )


def _native_spin_zbl_config() -> dict:
    cfg = copy.deepcopy(ZBL_CONFIG)
    cfg["spin"] = {"use_spin": [True, False], "scheme": "native"}
    return cfg


def _spin_system():
    """6 atoms (3 Ni spin-active, 3 O) with one close pair driving the ZBL."""
    coord = torch.tensor(
        [
            [
                [1.0, 1.0, 1.0],
                [1.9, 1.2, 1.1],  # close to atom 0 -> nontrivial ZBL
                [3.0, 2.0, 1.0],
                [1.0, 3.0, 2.0],
                [3.5, 1.0, 2.0],
                [2.0, 2.0, 3.0],
            ]
        ],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64)
    spin = 0.1 * torch.ones_like(coord)
    box = (6.0 * torch.eye(3, dtype=torch.float64)).reshape(1, 9)
    return coord, atype, spin, box


def test_native_spin_with_bridging() -> None:
    """Only the learned term consumes moments, including after a portable reload."""
    model = _make_sensitive_model(_native_spin_zbl_config())
    coord, atype, spin, box = _spin_system()
    out = forward_graph(model, coord, atype, spin=spin, box=box)
    torch.testing.assert_close(out["mask_mag"], (atype == 0).unsqueeze(-1))
    assert out["force_mag"].abs().max() > 1e-8
    learned = (
        NativeSpinEnergyModel(
            atomic_model_=model.atomic_model.models[0], spin=model.spin
        )
        .cpu()
        .eval()
    )
    combined = forward_graph(model, coord, atype, spin=spin)
    baseline = forward_graph(learned, coord, atype, spin=spin)
    delta = (combined["energy"] - baseline["energy"]).item()
    ref = ZBL.total(coord[0].numpy(), atype[0].numpy())
    np.testing.assert_allclose(delta, ref, rtol=1e-10, atol=1e-10)
    assert delta > 1e-3
    torch.testing.assert_close(
        combined["force_mag"], baseline["force_mag"], rtol=1e-12, atol=1e-12
    )
    data = model.serialize()
    assert data["type"] == "native_spin"
    restored = BaseModel.deserialize(data).cpu().eval()
    actual = forward_graph(restored, coord, atype, spin=spin, box=box)
    for key in ("energy", "force", "force_mag"):
        assert torch.isfinite(out[key]).all(), key
        torch.testing.assert_close(
            out[key], actual[key], rtol=1e-12, atol=1e-12, msg=key
        )


def test_bridging_defaults() -> None:
    """Without options the truncation and the clamp take their defaults.

    The truncation reaches the analytical term and the clamp the learned
    child's descriptor, which starts every pair at its covalent bond length;
    ``bridging_clamp: null`` leaves the learned part reading every separation.
    """
    cfg = copy.deepcopy(ZBL_CONFIG)
    cfg.pop("bridging_truncation")
    cfg.pop("bridging_clamp")
    learned, analytical = build(cfg).atomic_model.models
    assert analytical.potential.truncation == DEFAULT_TRUNCATION
    clamp = learned.descriptor.contact_clamp
    assert clamp.inner == DEFAULT_CLAMP
    np.testing.assert_allclose(
        clamp.edges.cpu().numpy(),
        ContactClamp.initial_edges(TYPE_MAP),
        rtol=0.0,
        atol=1e-12,
    )

    cfg["bridging_clamp"] = None
    learned, analytical = build(cfg).atomic_model.models
    assert learned.descriptor.contact_clamp is None
    assert analytical.potential.truncation == DEFAULT_TRUNCATION


@pytest.mark.parametrize("preset", ["dpa4.5-nano-v20261111", "dpa4c-mini-v20261111"])
def test_property_contact_geometry(preset: str) -> None:
    """Property and energy heads share contact geometry but only energy adds NLH."""
    config = {
        "preset": preset,
        "type_map": TYPE_MAP,
        "bridging_method": "nlh",
        "descriptor": {"seed": 7},
    }
    coord, atype = (torch.cat(x) for x in zip(_dimer(0.4), _dimer(0.7), strict=True))
    head = {"type": "property", "property_name": "gap", "seed": 11}
    custom = {**config, "bridging_clamp": 0.65, "bridging_support": 2}
    with pytest.raises(ValueError, match="contact_clamp"):
        build({**custom, "descriptor": {"contact_clamp": 0.85}, "fitting_net": head})
    clamp = build({**custom, "fitting_net": head}).get_descriptor().contact_clamp
    assert (clamp.inner, clamp.support) == (0.65, 2)
    shared = _make_sensitive_model(config)
    gaps = []
    for options, potential, clamp in (
        ({}, True, True),
        ({"bridging_method": "none"}, False, False),
        ({"bridging_clamp": None}, True, False),
    ):
        params = {**config, **options}
        energy = build(params) if options else shared
        prop = build({**params, "fitting_net": head}).cpu().eval()
        prop.get_descriptor().share_params(
            shared.get_descriptor(), shared_level=0, resume=True
        )
        assert isinstance(energy, LinearEnergyModel) == potential
        assert prop.atomic_model.fused_decomposition()[1] is None
        for model in (energy, prop):
            assert (model.get_descriptor().contact_clamp is not None) == clamp
        gaps.append(forward_graph(prop, coord, atype)["gap"])
    clamped, unbridged, unclamped = gaps
    torch.testing.assert_close(clamped[0], clamped[1])
    torch.testing.assert_close(unbridged, unclamped)
    assert not torch.allclose(unbridged[0], unbridged[1])


def test_bridged_metadata_carries_charge_spin_dim(tmp_path: Path) -> None:
    """The bridged archive declares the charge-spin input of its learned child."""
    config = copy.deepcopy(ZBL_CONFIG)
    config["descriptor"]["add_chg_spin_ebd"] = True
    model = build(config).to(torch.device("cpu")).eval()
    path = tmp_path / "bridged.pt2"
    request = execution.Request(outputs=("energy",))
    deploy.freeze(
        model, path, entries=((request, execution.Target(torch.device("cpu"))),)
    )
    with infer.open_session(path, device="cpu") as session:
        assert session.input_specs["charge_spin"].axes == (2,)
