# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from tests.cases.data.cluster import (
    five_atom_cluster,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CONFIG,
    evaluate,
    make_charge_descriptor,
    make_spin_descriptor,
)

pytestmark = pytest.mark.cpu_ci


#: Per-type moment scales of the calibration corpus. The second magnetic type
#: is rare and carries a much larger moment than the first.
CORPUS_MOMENT_SCALE = (1.0, 4.0, 0.0)


def test_roundtrip_preserves_calibrated_masses_and_output() -> None:
    positions, site_types = five_atom_cluster()
    descriptor = DescrptDPA4C(**CONFIG)
    descriptor.compute_input_stats([{"coord": positions, "atype": site_types}])
    reference = evaluate(descriptor)

    # The two neighborhood masses are standardized rather than merely
    # rescaled: their information lies on an offset far larger than any
    # other invariant carries, so only these coordinates take a mean.
    geometry_end = descriptor.get_dim_out() - descriptor.channels
    mass = slice(geometry_end - 2, geometry_end)
    assert (descriptor.mean[mass] > 0.0).all()
    assert torch.count_nonzero(descriptor.mean) == 2

    data = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(data)
    result = evaluate(restored)
    assert torch.equal(result, reference)
    assert torch.equal(restored.mean, descriptor.mean)
    assert torch.equal(restored.stddev, descriptor.stddev)


def periodic_sample(
    rng: np.random.Generator, types: list[int], frames: int, cell: float
) -> dict[str, np.ndarray]:
    """Draw independent frames of the same composition in a cubic cell."""
    return {
        "coord": rng.uniform(0.0, cell, size=(frames, len(types), 3)),
        "atype": np.tile(types, (frames, 1)),
        "box": np.tile(np.eye(3).reshape(1, 9) * cell, (frames, 1)),
    }


def periodic_graph(
    sample: dict[str, np.ndarray], cutoff: float
) -> tuple[NeighborGraph, torch.Tensor]:
    coord = torch.from_numpy(sample["coord"])
    atype = torch.from_numpy(sample["atype"])
    box = torch.from_numpy(sample["box"])
    return build_neighbor_graph(coord, atype, box, cutoff), atype.flatten()


def magnetic_sample() -> dict[str, np.ndarray]:
    """Sample one rare magnetic atom per frame alongside common and inert types."""
    rng = np.random.default_rng(47)
    sample = periodic_sample(rng, [0, 0, 0, 2, 0, 2, 0, 0, 2, 0, 0, 1], 8, 9.0)
    scale = np.take(CORPUS_MOMENT_SCALE, sample["atype"])[..., None]
    sample["spin"] = rng.normal(size=sample["coord"].shape) * scale
    return sample


def calibrated_descriptor(corpus: list[dict]) -> DescrptDPA4C:
    """Return a three-type magnetic descriptor calibrated on ``corpus``."""
    descriptor = make_spin_descriptor(ntypes=3, use_spin=[True, True, False])
    descriptor.compute_input_stats(corpus)
    return descriptor


def test_calibration_of_magnetic_moments_and_spin_coordinates() -> None:
    sample = magnetic_sample()
    descriptor = calibrated_descriptor([sample])
    reference = np.ones(4)
    square = np.sum(sample["spin"] ** 2, axis=-1)
    for kind in (0, 1):
        reference[kind] = np.sqrt(np.mean(square[sample["atype"] == kind]))
    np.testing.assert_allclose(descriptor.spin.spin_reference, reference, rtol=1e-12)
    # The rare species keeps its own scale rather than the population one, so
    # the conditioned moments of the two magnetic types land on one scale.
    assert reference[1] / reference[0] > 3.0
    # A type observed only with a vanishing moment, and the padding row, keep
    # the unit reference that leaves the raw spin untouched.
    assert descriptor.spin.spin_reference[2] == 1.0
    assert descriptor.spin.spin_reference[3] == 1.0

    stddev = descriptor.stddev[descriptor.spin_output_slice()]
    # Every spin coordinate activates on a magnetic corpus, so none of them
    # falls back to the identity preconditioner, and none is driven to the
    # extreme gain of an unanchored spin table.
    assert (stddev > 0.0).all()
    assert not (stddev == 1.0).any()
    assert float(stddev.max() / stddev.min()) < 1.0e4

    # Both input packings calibrate the same observed moments.
    renamed = sample.copy()
    renamed["model_spin"] = renamed.pop("spin")
    other = calibrated_descriptor([renamed])
    assert torch.equal(other.spin.spin_reference, descriptor.spin.spin_reference)
    assert torch.equal(other.stddev, descriptor.stddev)


def test_calibration_rejects_a_corpus_without_moments() -> None:
    # A key mismatch would otherwise leave a unit reference magnitude and an
    # identity preconditioner on most spin coordinates, with no error.
    sample = magnetic_sample()
    del sample["spin"]
    with pytest.raises(ValueError, match="requires a per-node magnetic"):
        calibrated_descriptor([sample])


@torch.no_grad()
def test_sparse_moments_keep_half_precision_spin_features_finite() -> None:
    """A single active moment gives a quartic response outside the FP16 range."""
    grid = np.indices((4, 2, 2)).reshape(3, -1).T * 1.15
    coord = grid + np.random.default_rng(71).uniform(-0.06, 0.06, (64, 16, 3))
    atype = np.zeros(coord.shape[:2], dtype=np.int64)
    spin = np.zeros_like(coord)
    spin[0, 0, 2] = 1.0
    descriptor = DescrptDPA4C(
        rcut=3.0,
        ntypes=1,
        channels=8,
        n_radial=4,
        n_blocks=2,
        use_spin=[True],
        precision="float16",
        seed=1,
    )
    descriptor.compute_input_stats([{"coord": coord, "atype": atype, "spin": spin}])
    reference = descriptor.spin.spin_reference
    assert torch.equal(reference, reference.new_tensor([1 / 32, 1.0]))
    block = descriptor.spin_output_slice()
    assert (descriptor.stddev[block] == 1.0).all()
    types = torch.from_numpy(atype[:1])
    moments = torch.from_numpy(spin[0])
    graph = build_neighbor_graph(
        torch.from_numpy(coord[:1]), types, None, descriptor.get_rcut()
    )
    closed = descriptor.call_graph(graph, types[0], spin=moments).invariant
    assert not torch.count_nonzero(closed[:, block])
    descriptor.spin.spin_gate.fill_(1 / 1024)
    opened = descriptor.call_graph(graph, types[0], spin=moments).invariant
    assert torch.isfinite(opened).all()
    # One nonzero neighbor makes the quadrupole self-contraction the
    # square of the first weighted sum of squared spin norms.
    width = descriptor.spin.vector_width
    gram = opened[:, block][:, width * (width + 1) // 2 + 1]
    magnitude = opened[:, block][:, -2 * descriptor.spin.spin_channels]
    assert gram.max() * 1024 > np.finfo(np.float16).max
    torch.testing.assert_close(gram, magnitude**2 * 1024, rtol=1e-6, atol=0)


def test_narrow_types_select_the_same_pairs_in_calibration_and_inference() -> None:
    positions, site_types = five_atom_cluster()
    types = torch.from_numpy(site_types + 16)
    coord = torch.from_numpy(positions)
    graph = build_neighbor_graph(coord, types, None, CONFIG["rcut"])
    for excluded in ([], [(16, 17)]):
        descriptor = DescrptDPA4C(**{**CONFIG, "ntypes": 18}, exclude_types=excluded)
        descriptor.compute_input_stats([{"coord": coord, "atype": types}])
        reference = descriptor.call_graph(graph, types[0]).invariant
        expected_scale = descriptor.stddev.clone()
        for dtype in (torch.int8, torch.uint8):
            narrow = types.to(dtype)
            descriptor.compute_input_stats([{"coord": coord, "atype": narrow}])
            assert torch.equal(descriptor.stddev, expected_scale)
            assert torch.equal(
                descriptor.call_graph(graph, narrow[0]).invariant, reference
            )


def test_charge_calibration_broadcasts_single_pairs() -> None:
    """An explicit row per frame and either single-pair shape are equivalent."""
    sample = periodic_sample(np.random.default_rng(3), [0, 1] * 4, 6, 9.0)
    pair = np.array([[-1.0, 2.0]])
    explicit = make_charge_descriptor()
    explicit.compute_input_stats([{**sample, "charge_spin": np.tile(pair, (6, 1))}])
    for condition in (pair, pair[0]):
        broadcast = make_charge_descriptor()
        broadcast.compute_input_stats([{**sample, "charge_spin": condition}])
        assert torch.equal(broadcast.mean, explicit.mean)
        assert torch.equal(broadcast.stddev, explicit.stddev)
    default = make_charge_descriptor()
    default.compute_input_stats([sample])
    assert not torch.allclose(explicit.stddev, default.stddev)


def test_calibration_samples_each_frame_charge_state() -> None:
    """Calibrated geometric features attain the type-table RMS on mixed states."""
    sample = periodic_sample(np.random.default_rng(3), [0, 1] * 4, 6, 9.0)
    states = np.tile([[-1.0, 2.0], [2.0, 3.0]], (3, 1))
    descriptor = make_charge_descriptor()
    descriptor.compute_input_stats([{**sample, "charge_spin": states}])

    # Read the complete batch with explicit frame conditions. Calibration
    # draws single frames and must associate each one with the same state.
    graph, types = periodic_graph(sample, descriptor.get_rcut())
    conditions = torch.from_numpy(states)
    features = descriptor.call_graph(graph, types, charge_spin=conditions).invariant
    with pytest.raises(ValueError, match="charge_spin"):
        descriptor.call_graph(graph, types, charge_spin=conditions.T)
    with pytest.raises(ValueError, match="charge_spin"):
        descriptor.compute_input_stats([{**sample, "charge_spin": states.T}])
    geometry = features[:, : -descriptor.channels]
    table = descriptor.type_embedding()[: descriptor.ntypes]
    target = table.square().mean().sqrt()
    rms = geometry.square().mean(dim=0).sqrt()
    torch.testing.assert_close(rms, target.expand_as(rms), rtol=1e-12, atol=0)
    assert (geometry[:, -2:].mean(dim=0).abs() < 1e-12).all()


def floor_descriptor(density_floor: float) -> DescrptDPA4C:
    return DescrptDPA4C(
        **{**CONFIG, "rcut": 4.0, "seed": 5}, density_floor=density_floor
    )


def test_calibration_resolves_small_changes_in_neighbor_mass() -> None:
    """The variance of two nearby masses can be below the rounding of E[m²]."""
    descriptor = floor_descriptor(0.0)
    coord = np.zeros((2, 2, 3))
    coord[:, 1, 0] = [2.0, 2.0 + 1e-8]
    types = np.zeros((2, 2), dtype=np.int64)
    descriptor.compute_input_stats([{"coord": coord, "atype": types}])
    features = evaluate(descriptor, coord, types)
    masses = features[:, :, -descriptor.channels - 2 : -descriptor.channels]
    table = descriptor.type_embedding()[: descriptor.ntypes]
    target = table.square().mean().sqrt().expand_as(masses[0])
    torch.testing.assert_close(masses[0], target, rtol=1e-7, atol=0)
    torch.testing.assert_close(masses[1], -target, rtol=1e-7, atol=0)
    data = descriptor.serialize()
    data["@variables"]["stddev"][0] = np.inf
    with pytest.raises(ValueError, match="scales"):
        DescrptDPA4C.deserialize(data)


def test_the_absolute_floor_has_no_measured_state() -> None:
    """An unset floor keeps the default and stores no envelope mass."""
    descriptor = floor_descriptor(0.0)
    assert descriptor._degree_floor() == pytest.approx(0.25)
    assert "envelope_mass" not in descriptor.serialize()["@variables"]
    sample = periodic_sample(np.random.default_rng(31), [0, 1] * 6, 4, 8.0)
    descriptor.compute_input_stats([sample])
    assert "envelope_mass" not in descriptor.serialize()["@variables"]
    restored = DescrptDPA4C.deserialize(descriptor.serialize())
    assert restored.density_floor == 0.0
    assert not hasattr(restored, "envelope_mass")


def test_calibrated_floor_uses_mean_squared_envelope_mass() -> None:
    """Reconstruct the mass from all periodic pair distances in the cubic cell."""
    sample = periodic_sample(np.random.default_rng(31), [0, 1] * 6, 4, 8.0)
    descriptor = floor_descriptor(8.0)
    descriptor.compute_input_stats([sample])
    coord = sample["coord"]
    # The cutoff is half the box length, so one minimum image suffices.
    delta = coord[:, :, None, :] - coord[:, None, :, :]
    delta -= 8.0 * np.rint(delta / 8.0)
    x = np.linalg.norm(delta, axis=-1) / 4.0
    x = x[(x > 0.0) & (x < 1.0)]
    envelope = (1 - x) ** 4 * (1 + 4 * x + 10 * x**2 + 20 * x**3 + 35 * x**4)
    mean_mass = np.sum(envelope**2) / sample["atype"].size
    np.testing.assert_allclose(descriptor.envelope_mass, [mean_mass], rtol=1e-12)
    assert descriptor._degree_floor() == pytest.approx(8.0 * mean_mass)

    record = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(record)
    for mass in ([0.0], [np.nan], [1.0, 2.0]):
        record["@variables"]["envelope_mass"] = np.array(mass)
        with pytest.raises(ValueError, match="envelope_mass"):
            DescrptDPA4C.deserialize(record)
    assert restored.density_floor == 8.0
    assert torch.equal(restored.envelope_mass, descriptor.envelope_mass)
    assert restored._degree_floor() == pytest.approx(descriptor._degree_floor())


def test_the_floor_raises_a_negative_value() -> None:
    with pytest.raises(ValueError, match="density_floor"):
        floor_descriptor(-1.0)


def test_a_floor_record_without_its_mass_keeps_the_default() -> None:
    """A version-4 record without density_floor uses the absolute floor."""
    data = floor_descriptor(0.0).serialize()
    del data["density_floor"]
    data["@version"] = 4
    restored = DescrptDPA4C.deserialize(data)
    assert restored.density_floor == 0.0
    assert restored._degree_floor() == pytest.approx(0.25)


def test_shared_replicas_merge_their_measured_masses() -> None:
    """Two branches entering training average their masses by atom count."""
    base = floor_descriptor(8.0)
    replica = floor_descriptor(8.0)
    base.envelope_mass[...] = 2.0
    base.envelope_count = 3.0
    replica.envelope_mass[...] = 6.0
    replica.envelope_count = 1.0
    replica.share_params(base, 0, model_prob=1.0)
    assert base.envelope_mass[0] == pytest.approx(3.0)
    assert replica.envelope_mass is base.envelope_mass
    assert base.envelope_count == replica.envelope_count == 4.0
    # A restored checkpoint already carries the merged mass, so a resume
    # shares the value without folding it in a second time.
    survivor = floor_descriptor(8.0)
    survivor.envelope_mass[...] = 4.0
    survivor.envelope_count = 2.0
    survivor.share_params(base, 0, resume=True)
    assert base.envelope_mass[0] == pytest.approx(3.0)
    assert survivor.envelope_mass is base.envelope_mass
    assert base.envelope_count == 4.0


def test_calibration_ignores_condition_placeholders_and_padding() -> None:
    """Unavailable condition placeholders and padding atoms do not enter calibration."""
    sample = periodic_sample(np.random.default_rng(11), [0, 1] * 4, 4, 9.0)
    default_desc = make_charge_descriptor()
    default_desc.compute_input_stats([sample])

    # A placeholder charge_spin with find_charge_spin=False falls back to default_chg_spin.
    placeholder_desc = make_charge_descriptor()
    placeholder_desc.compute_input_stats(
        [
            {
                **sample,
                "charge_spin": np.full((4, 2), 0.5),
                "find_charge_spin": False,
            }
        ]
    )
    assert torch.equal(placeholder_desc.mean, default_desc.mean)
    assert torch.equal(placeholder_desc.stddev, default_desc.stddev)

    # A placeholder spin with find_spin=False is rejected instead of calibrating on it.
    mag = magnetic_sample()
    mag["find_spin"] = False
    with pytest.raises(ValueError, match="requires a per-node magnetic"):
        calibrated_descriptor([mag])

    # Padding columns (-1) and an all-padding frame are excluded from calibration.
    nf, nloc = sample["atype"].shape
    padded_coord = np.full((nf + 1, nloc + 1, 3), np.nan)
    padded_coord[:nf, :nloc] = sample["coord"]
    padded_atype = np.full((nf + 1, nloc + 1), -1, dtype=np.int64)
    padded_atype[:nf, :nloc] = sample["atype"]
    padded_box = np.vstack([sample["box"], sample["box"][:1]])
    padded_desc = make_charge_descriptor()
    padded_desc.compute_input_stats(
        [{"coord": padded_coord, "atype": padded_atype, "box": padded_box}]
    )
    assert torch.equal(padded_desc.mean, default_desc.mean)
    assert torch.equal(padded_desc.stddev, default_desc.stddev)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_high_symmetry_and_constant_mass_calibration(precision: str) -> None:
    """High-symmetry crystals and constant-mass samples avoid noise-scale blowup."""
    rng = np.random.default_rng(42)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rot) < 0:
        rot[:, 0] = -rot[:, 0]

    fcc_frac = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    )
    diamond_frac = np.vstack([fcc_frac, fcc_frac + 0.25])

    def crystal_eos(
        frac: np.ndarray,
        lengths: np.ndarray,
        rotation: np.ndarray | None,
        shift: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        coords, boxes = [], []
        for a in lengths:
            box = np.eye(3) * a
            coord = frac @ box
            if rotation is not None:
                box = box @ rotation.T
                coord = coord @ rotation.T
            if shift is not None:
                coord = coord + shift
            coords.append(coord)
            boxes.append(box.reshape(9))
        return {
            "coord": np.stack(coords),
            "box": np.stack(boxes),
            "atype": np.zeros((len(lengths), len(frac)), dtype=np.int64),
        }

    spec = {
        "rcut": 6.0,
        "ntypes": 1,
        "channels": 16,
        "lmax": 3,
        "basis_type": "gaussian/fix",
        "density_floor": 8.0,
        "precision": precision,
        "seed": 7,
    }
    shift = np.array([100.3, -237.7, 512.1])
    fcc_aligned = crystal_eos(fcc_frac, np.linspace(3.4, 3.8, 4), None)
    fcc_rotated = crystal_eos(fcc_frac, np.linspace(3.4, 3.8, 4), rot, shift)
    fcc_single = crystal_eos(fcc_frac, np.array([3.6]), rot, shift)
    diamond_rot = crystal_eos(diamond_frac, np.linspace(5.2, 5.6, 4), rot, shift)

    d_aligned = DescrptDPA4C(**spec)
    d_aligned.compute_input_stats([fcc_aligned])
    d_rotated = DescrptDPA4C(**spec)
    d_rotated.compute_input_stats([fcc_rotated])
    # Symmetry-cancelled degrees fall back to rotation- and translation-invariant scales.
    torch.testing.assert_close(d_aligned.stddev, d_rotated.stddev, rtol=1e-5, atol=0)

    # High-frequency Bessel basis in a single-shell crystal also cancels cleanly.
    bessel_spec = {**spec, "rcut": 3.0, "basis_type": "bessel/fix"}
    d_bessel_a = DescrptDPA4C(**bessel_spec)
    d_bessel_a.compute_input_stats([fcc_aligned])
    d_bessel_r = DescrptDPA4C(**bessel_spec)
    d_bessel_r.compute_input_stats([fcc_rotated])
    torch.testing.assert_close(d_bessel_a.stddev, d_bessel_r.stddev, rtol=1e-5, atol=0)

    # Displacing one atom by 1e-3 A keeps calibrated features O(1), not 1e13..1e47.
    displaced = {key: value[:1].copy() for key, value in fcc_rotated.items()}
    displaced["coord"][0, 0, 0] += 1e-3
    g_disp, types = periodic_graph(displaced, d_rotated.get_rcut())
    out = d_rotated.call_graph(g_disp, types).invariant
    assert torch.isfinite(out).all()
    assert out.abs().max() < 50.0

    # Single-frame crystal has constant neighborhood masses and calibrates cleanly.
    d_single = DescrptDPA4C(**spec)
    d_single.compute_input_stats([fcc_single])
    assert torch.isfinite(d_single.stddev).all() and (d_single.stddev > 0.0).all()

    # Diamond Si cancels l=1,2 but keeps active l=3 at the exact target RMS.
    d_diamond = DescrptDPA4C(**spec)
    d_diamond.compute_input_stats([diamond_rot])
    table = d_diamond.type_embedding()[:1]
    target = table.double().square().mean().sqrt()
    g_dia, types = periodic_graph(diamond_rot, d_diamond.get_rcut())
    dia_feat = d_diamond.call_graph(g_dia, types).invariant
    l3_gram_start = d_diamond.channels + d_diamond.readout.gram_offsets[2]
    l3_gram_end = d_diamond.channels + d_diamond.readout.gram_offsets[3]
    l3_rms = dia_feat[:, l3_gram_start:l3_gram_end].double().square().mean(dim=0).sqrt()
    torch.testing.assert_close(l3_rms, target.expand_as(l3_rms), rtol=1e-5, atol=0)

    # Isolated atoms with an absolute floor calibrate to finite positive scales.
    d_iso = DescrptDPA4C(**{**spec, "density_floor": 0.0})
    d_iso.compute_input_stats(
        [{"coord": np.zeros((1, 1, 3)), "atype": np.zeros((1, 1), dtype=np.int64)}]
    )
    assert torch.isfinite(d_iso.stddev).all() and (d_iso.stddev > 0.0).all()


def test_half_precision_calibration_preserves_signal_and_rejects_overflow() -> None:
    """Half-precision calibration matches float32 scales and rejects active overflow."""
    from deepmd.dpmodel.descriptor.dpa4c.network.calibration import (
        output_calibration,
    )

    sample = periodic_sample(np.random.default_rng(19), [0] * 16, 6, 8.0)
    spec = {
        "rcut": 5.0,
        "ntypes": 1,
        "channels": 16,
        "lmax": 3,
        "basis_type": "gaussian/fix",
        "density_floor": 8.0,
        "seed": 7,
    }
    d_f32 = DescrptDPA4C(**spec, precision="float32")
    d_f32.compute_input_stats([sample])
    d_bf16 = DescrptDPA4C(**spec, precision="bfloat16")
    d_bf16.compute_input_stats([sample])
    assert d_bf16.envelope_mass.dtype == torch.bfloat16
    assert torch.isfinite(d_bf16.envelope_mass).all()
    assert torch.isfinite(d_bf16.stddev).all() and (d_bf16.stddev > 0).all()
    # Geometry-precision evaluation preserves active mass and harmonic scales in bfloat16.
    torch.testing.assert_close(
        d_bf16.stddev.double(),
        d_f32.stddev.double(),
        rtol=5e-2,
        atol=0,
    )

    # Active scales that overflow float16 must still fail storage validation.
    overflow_frames = [np.full((4, 6), 1.0e6, dtype=np.float64)]
    overflow_frames[0][:, 2:4] = np.array(
        [[10.0, 5.0], [11.0, 5.5], [12.0, 6.0], [13.0, 6.5]]
    )
    mean, stddev = output_calibration(
        overflow_frames,
        slice(2, 2),
        np.ones((1, 2), dtype=np.float64),
        1.0e-12,
        geometric_bounds=lambda: (np.array([1.0e-12, 1.0e-12]), np.array([1.0, 1.0])),
        storage_dtype=np.dtype(np.float16),
    )
    assert np.all(stddev[:2] > np.finfo(np.float16).max)
    d_f16 = DescrptDPA4C(**{**spec, "channels": 8, "lmax": 2, "precision": "float16"})
    bad_std = np.ones(d_f16.get_dim_out(), dtype=np.float64)
    bad_std[0] = float(stddev[0])
    with pytest.raises(ValueError, match="scales"):
        d_f16.set_stat_mean_and_stddev(np.zeros_like(bad_std), bad_std)


def test_magnetic_calibration_uses_every_selected_frame() -> None:
    sample = periodic_sample(np.random.default_rng(7), [0], 65, 9.0)
    sample["spin"] = np.zeros_like(sample["coord"])
    sample["spin"][:, 0, 2] = 1.0
    sample["spin"][63, 0, 2] = 3.0
    parts = [
        {k: v[rows] for k, v in sample.items()} for rows in (slice(64), slice(64, 65))
    ]
    for corpus in ([sample], parts):
        descriptor = calibrated_descriptor(corpus)
        np.testing.assert_allclose(
            descriptor.spin.spin_reference[0], np.sqrt(73 / 65), rtol=1e-12
        )


def test_quadrupole_scales_are_independent_of_vector_width() -> None:
    """The six axial neighbors cancel the quadrupole in every channel."""
    sample = {
        "coord": np.zeros((1, 1, 3)),
        "atype": np.zeros((1, 1), dtype=np.int64),
        "box": (2.5 * np.eye(3)).reshape(1, 9),
    }
    # Both models have identical radial weights and degree-two alignment.
    # The ten Gram scales must include even the channels absent at degree one.
    standard = DescrptDPA4C(**CONFIG)
    narrow = DescrptDPA4C(**CONFIG, degree_channels=[8, 2, 4])
    standard.compute_input_stats([sample])
    narrow.compute_input_stats([sample])
    torch.testing.assert_close(
        narrow.stddev[8 + 3 : 8 + 3 + 10],
        standard.stddev[8 + 10 : 8 + 10 + 10],
        rtol=1e-12,
        atol=0.0,
    )
