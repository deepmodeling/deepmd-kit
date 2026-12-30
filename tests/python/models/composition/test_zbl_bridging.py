# SPDX-License-Identifier: LGPL-3.0-or-later
"""Clamped learned energies, analytical contact forces and training statistics."""

import contextlib
import copy
import os
from collections.abc import (
    Iterator,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.neighbor.short_range import (
    DEFAULT_CLAMP,
    DEFAULT_TRUNCATION,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
    EnergyModel,
    LinearEnergyModel,
    NativeSpinEnergyModel,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.export.metadata import (
    archive_metadata,
)

from ....cases.models.bridging import (
    CLAMP,
    RCUT,
    TRUNCATION,
    TYPE_MAP,
    ZBL_CONFIG,
)
from ....cases.models.dpa4 import (
    jitter_zero_arrays,
)
from ....cases.paths import (
    NIO_SINGLE,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from .zbl import (
    ZBLReference,
)

ZBL = ZBLReference(TYPE_MAP, TRUNCATION)
#: Data edges in Å of (Ni-Ni, Ni-O, O-O) with the fixed edge of the padding
#: type. They sit away from the covalent start, so a model that ignored the
#: recorded edges would read different separations.
EDGES = np.array([[1.0, 1.9, 1.0], [1.9, 1.5, 1.0], [1.0, 1.0, 1.0]])


def _close_pair_system(cpu):
    """Six atoms in a periodic cell, with a close Ni-Ni pair among ordinary ones."""
    generator = torch.Generator(device=cpu).manual_seed(GLOBAL_SEED + 2)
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


@contextlib.contextmanager
def _without_clamp(descriptor: torch.nn.Module) -> Iterator[None]:
    """Evaluate a bridged descriptor as if it had no contact clamp."""
    clamp = descriptor.contact_clamp
    descriptor.contact_clamp = None
    try:
        yield
    finally:
        descriptor.contact_clamp = clamp


def _make_sensitive_model(config: dict | None = None) -> torch.nn.Module:
    """Build a bridged model whose learned part depends on geometry.

    A fresh DPA4 zero-initializes its residual projections and is
    architecturally input-independent in those paths, so the weights are
    jittered (see ``dpa4_fixtures.jitter_zero_arrays``); otherwise every
    comparison of learned energies below would compare constants.
    """
    model = get_model(copy.deepcopy(ZBL_CONFIG if config is None else config))
    learned = model.atomic_model.models[0]
    if isinstance(learned.descriptor, DescrptDPA4):
        learned.descriptor = DescrptDPA4.deserialize(
            jitter_zero_arrays(learned.descriptor.serialize(), np.random.default_rng(3))
        )
    return model.to(torch.device("cpu")).eval()


def test_window_checkpoint_requires_retraining(tmp_path: Path) -> None:
    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.infer import (
        DeepPot,
    )

    config = copy.deepcopy(ZBL_CONFIG)
    del config["bridging_clamp"], config["bridging_truncation"]
    state = ModelState(
        get_model(copy.deepcopy(config)), model_params=config
    ).state_dict()
    # A window-based checkpoint stores the learned weights at version 1.3
    # but has no trained contact record.
    for key in list(state):
        if ".contact_clamp." in key:
            del state[key]
        elif key.endswith(".version_tensor"):
            state[key] = torch.full_like(state[key], 1.3)
    checkpoint = tmp_path / "window.pt"
    torch.save({"model": state}, checkpoint)
    with pytest.raises(ValueError, match="requires retraining"):
        DeepPot(str(checkpoint))


class TestZBLBridgingTorch:
    @classmethod
    def setup_class(cls) -> None:
        cls.torch_model = _make_sensitive_model()
        cls.descriptor = cls.torch_model.atomic_model.models[0].descriptor
        _set_edges(cls.descriptor.contact_clamp, EDGES)
        cls.learned = EnergyModel(
            atomic_model_=cls.torch_model.atomic_model.models[0]
        ).eval()
        cls.coord, cls.atype, cls.box = _close_pair_system(torch.device("cpu"))

    def _learned_energy(self, coord: torch.Tensor, atype: torch.Tensor) -> float:
        """Energy in eV of the learned model alone in an open box."""
        out = self.learned(coord, atype, box=None)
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
        expt = model(coord, atype)
        # In all three scopes the Ni-O pair is excluded from the learned child,
        # so its baseline is the isolated-atom (edge-free) dimer energy.
        isolated = learned(*_dimer(10.0))["energy"].item()
        assert expt["energy"].item() - isolated == pytest.approx(reference, abs=1e-9)
        assert (expt["force"].abs().max().item() > 1.0) == (scope == "descriptor")

    def test_composition_is_learned_plus_truncated_zbl(self) -> None:
        """Composition energy == learned child + truncated ZBL of every pair.

        In an open box the in-test reference is a direct double loop over the
        pairs, which has no periodic images and so is the complete answer. The
        learned child alone carries the same contact clamp, so the difference
        is the analytical term alone.
        """
        e_sum = self.torch_model.forward(self.coord, self.atype)["energy"]
        e_learned = self.learned(self.coord, self.atype)["energy"]
        ref = ZBL.total(self.coord[0].numpy(), self.atype[0].numpy())
        assert ref > 1e-3
        np.testing.assert_allclose(
            float((e_sum - e_learned).sum().detach()), ref, rtol=1e-10, atol=1e-10
        )
        # in the periodic cell the term is positive as well
        e_box = self.torch_model.forward(self.coord, self.atype, box=self.box)
        e_box_learned = self.learned(self.coord, self.atype, box=self.box)
        assert float((e_box["energy"] - e_box_learned["energy"]).sum().detach()) > 1e-3

    def test_a_dimer_below_the_freeze_reads_one_separation(self) -> None:
        """The learned energy of a dimer is constant at and below ``a e``.

        The clamp freezes the separation the descriptor reads at ``(1 + a) e / 2``
        for every separation up to ``a e``, so the learned energy of an Ni-O
        dimer is the same for all of them, while it still follows the pair in
        the transition zone between ``a e`` and ``e``. The composition then
        changes only through the analytical term, whose force along the bond is
        the whole force on the pair there. The unclamped learned model reads
        every one of these separations and varies.
        """
        edge = float(EDGES[0, 1])
        freeze = CLAMP * edge
        frozen = [0.3, 0.6, 1.0, freeze]
        energies = [self._learned_energy(*_dimer(r)) for r in frozen]
        np.testing.assert_allclose(energies, energies[0], rtol=0.0, atol=1e-12)

        # anti-vacuity: the pair is read at one separation only because of the
        # clamp, and the transition zone and the edge are not frozen.
        with _without_clamp(self.descriptor):
            bare = [self._learned_energy(*_dimer(r)) for r in frozen]
        assert max(abs(e - bare[0]) for e in bare) > 1e-4
        ramp = [0.5 * (freeze + edge), edge]
        followed = [self._learned_energy(*_dimer(r)) for r in ramp]
        assert abs(followed[0] - followed[1]) > 1e-6

        # The analytical term is the only force along the bond in the frozen
        # zone; the learned model reads the same separation at every point.
        r, step = 0.6, 1.0e-5
        coord, atype = _dimer(r)
        force = self.torch_model(coord, atype, box=None)["force"]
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
        with _without_clamp(self.descriptor):
            unclamped = self._learned_energy(coord, atype)
        assert abs(reference - unclamped) > 1e-6

        clamp = self.descriptor.contact_clamp
        recorded = clamp.edges.detach().clone()
        try:
            _set_edges(clamp, np.full_like(EDGES, 0.5))
            lowered = self._learned_energy(coord, atype)
        finally:
            _set_edges(clamp, recorded.cpu().numpy())
        assert lowered == pytest.approx(unclamped, abs=1e-12)

    def test_force_matches_finite_difference(self) -> None:
        """F = -dE/dx through the shared-edge-leaf summed autograd."""
        eps = 1e-5
        out = self.torch_model.forward(self.coord, self.atype, box=self.box)
        force = out["force"].reshape(-1, 3)
        for atom, comp in ((1, 0), (2, 2)):  # close-pair atom + a far atom
            cp = self.coord.clone()
            cp[0, atom, comp] += eps
            ep = self.torch_model.forward(cp, self.atype, box=self.box)["energy"]
            cm = self.coord.clone()
            cm[0, atom, comp] -= eps
            em = self.torch_model.forward(cm, self.atype, box=self.box)["energy"]
            fd = -float((ep - em).sum()) / (2 * eps)
            np.testing.assert_allclose(
                float(force[atom, comp]), fd, rtol=1e-6, atol=1e-6
            )

    def test_plain_states_keep_recorded_contacts(self) -> None:
        """Plain weights contain no clamp data and must retain the target edges."""
        config = copy.deepcopy(ZBL_CONFIG)
        for key in ("bridging_method", "bridging_truncation", "bridging_clamp"):
            config.pop(key)
        state = get_model(config).atomic_model.state_dict()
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
        record = self.torch_model.atomic_model.models[0].descriptor.serialize()
        record["@version"] = 1.3
        record["config"].update(
            contact_clamp=None, inner_clamp_f_inner=None, inner_clamp_f_outer=None
        )
        del record["@variables"]["contact_clamp.edges"]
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
        out = self.torch_model.forward(self.coord, self.atype, box=self.box)
        out2 = m2.forward(self.coord, self.atype, box=self.box)
        torch.testing.assert_close(
            out["energy"], out2["energy"], rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize("support", [1, 3])
    def test_training_records_the_contacts(self, support: int) -> None:
        """A training forward records its batch and reads it as evaluation does.

        Every training batch is recorded before it is evaluated, and the clamp
        acts in training as in evaluation. With a support of one frame the
        edges come out as the shortest contacts of each pair of types in the
        batch, so every contact lies at or above its edge and the batch is read
        unchanged; the edges never rise on a later batch, and a pair of types
        the batch does not hold keeps its edge. With a support of three frames
        a single frame leaves every edge at its covalent start, and the batch
        is read through the clamp.
        """
        from deepmd.execution.neighbor.contact_clamp import (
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
            out = model(frame, atype, box=None)
            return float(out["energy"].detach().reshape(-1)[0])

        # at its initial edges the geometry lies inside the clamp
        model.eval()
        clamped = energy()
        with _without_clamp(descriptor):
            unclamped = energy()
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
    out = model(coord, atype, spin, box=box)
    torch.testing.assert_close(out["mask_mag"], (atype == 0).unsqueeze(-1))
    assert out["force_mag"].abs().max() > 1e-8
    learned = (
        NativeSpinEnergyModel(
            atomic_model_=model.atomic_model.models[0], spin=model.spin
        )
        .cpu()
        .eval()
    )
    combined = model(coord, atype, spin)
    baseline = learned(coord, atype, spin)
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
    actual = restored(coord, atype, spin, box=box)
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
    learned, analytical = get_model(cfg).atomic_model.models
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
    learned, analytical = get_model(cfg).atomic_model.models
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
    shared = _make_sensitive_model(config)
    gaps = []
    for options, potential, clamp in (
        ({}, True, True),
        ({"bridging_method": "none"}, False, False),
        ({"bridging_clamp": None}, True, False),
    ):
        params = {**config, **options}
        energy = get_model(params) if options else shared
        prop = get_model({**params, "fitting_net": head}).cpu().eval()
        prop.get_descriptor().share_params(
            shared.get_descriptor(), shared_level=0, resume=True
        )
        assert isinstance(energy, LinearEnergyModel) == potential
        assert prop.atomic_model.fused_decomposition()[1] is None
        for model in (energy, prop):
            assert (model.get_descriptor().contact_clamp is not None) == clamp
        gaps.append(prop(coord, atype)["gap"])
    clamped, unbridged, unclamped = gaps
    torch.testing.assert_close(clamped[0], clamped[1])
    torch.testing.assert_close(unbridged, unclamped)
    assert not torch.allclose(unbridged[0], unbridged[1])


def test_training_records_shortest_contacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepmd.config.compat import (
        update_deepmd_input,
    )
    from deepmd.config.input import (
        normalize,
    )
    from deepmd.train.tasks import (
        DEFAULT_TASK_KEY,
    )
    from deepmd.train.workflow import (
        get_trainer,
    )

    # With a one-frame support the edges follow the shortest contacts of
    # the training data, which the frame of this set pins down.
    config = {
        "model": {**copy.deepcopy(ZBL_CONFIG), "bridging_support": 1},
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
        },
        "training": {
            "training_data": {"systems": [NIO_SINGLE], "batch_size": 1},
            "validation_data": {
                "systems": [NIO_SINGLE],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": 2,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": 2,
        },
    }
    config = update_deepmd_input(config, warning=False)
    config = normalize(config)

    monkeypatch.chdir(tmp_path)
    trainer = get_trainer(config)
    task = trainer.tasks[DEFAULT_TASK_KEY]
    model = task.model
    assert type(model) is LinearEnergyModel
    # Start the edges, and the covalent start that caps them, above
    # every contact of the frame, so that the training steps have to
    # lower them to the shortest contacts.
    clamp = model.atomic_model.models[0].descriptor.contact_clamp
    high = np.ones((3, 3))
    high[:2, :2] = 10.0
    with torch.no_grad():
        clamp.start.copy_(torch.as_tensor(high, dtype=clamp.start.dtype))
    _set_edges(clamp, high)
    for step in range(2):
        result = trainer.train_step(task, step)
        assert result.step_applied
        rmse = result.display_metrics()["rmse"]
        assert torch.isfinite(rmse) and rmse > 0, f"invalid loss at step {step}"
    coord = np.load(os.path.join(NIO_SINGLE, "set.000", "coord.npy"))
    box = np.load(os.path.join(NIO_SINGLE, "set.000", "box.npy"))
    atype = np.loadtxt(os.path.join(NIO_SINGLE, "type.raw"), dtype=np.int64)
    np.testing.assert_allclose(
        clamp.edges.cpu().numpy()[:2, :2],
        _shortest_contacts(coord.reshape(-1, 3), atype, box.reshape(3, 3), RCUT),
        rtol=0.0,
        atol=1e-10,
    )


def _shortest_contacts(
    coord: np.ndarray, atype: np.ndarray, cell: np.ndarray, rcut: float
) -> np.ndarray:
    """Shortest periodic contact of every pair of types within the cutoff.

    Brute force over the lattice images, independent of the neighbor graph:
    the image range suffices for a cell whose heights exceed half the cutoff.

    Parameters
    ----------
    coord : np.ndarray
        Atomic coordinates with shape (N, 3) in Å.
    atype : np.ndarray
        Atom types with shape (N,).
    cell : np.ndarray
        Cell vectors as rows with shape (3, 3) in Å.
    rcut : float
        Cutoff radius in Å.

    Returns
    -------
    np.ndarray
        Symmetric matrix of shortest distances in Å with shape (T, T), ``inf``
        for a pair of types with no contact.
    """
    ntypes = int(atype.max()) + 1
    shortest = np.full((ntypes, ntypes), np.inf)
    shifts = np.array(
        [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]
    )
    offsets = shifts @ cell
    for i in range(len(atype)):
        for j in range(len(atype)):
            distance = np.linalg.norm(coord[j] + offsets - coord[i], axis=-1)
            distance = distance[(distance > 1e-8) & (distance < rcut)]
            if distance.size:
                pair = sorted((int(atype[i]), int(atype[j])))
                shortest[pair[0], pair[1]] = min(
                    shortest[pair[0], pair[1]], distance.min()
                )
                shortest[pair[1], pair[0]] = shortest[pair[0], pair[1]]
    return shortest


def test_bridged_metadata_carries_charge_spin_dim() -> None:
    """The bridged archive declares the charge-spin input of its learned child."""
    config = copy.deepcopy(ZBL_CONFIG)
    config["descriptor"]["add_chg_spin_ebd"] = True
    model = get_model(config).to(torch.device("cpu")).eval()
    meta = archive_metadata(model, lower_kind="graph")
    assert meta["dim_chg_spin"] > 0, (
        "the bridged model's metadata dropped charge_spin; the exported "
        "artifact would silently ignore the FiLM conditioning"
    )

    plain = copy.deepcopy(ZBL_CONFIG)
    plain["descriptor"]["add_chg_spin_ebd"] = True
    for key in ("bridging_method", "bridging_truncation", "bridging_clamp"):
        plain.pop(key, None)
    plain_model = get_model(plain).to(torch.device("cpu")).eval()
    plain_meta = archive_metadata(plain_model, lower_kind="graph")
    assert meta["dim_chg_spin"] == plain_meta["dim_chg_spin"]
