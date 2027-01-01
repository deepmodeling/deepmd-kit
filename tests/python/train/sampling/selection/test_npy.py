# SPDX-License-Identifier: LGPL-3.0-or-later
import warnings
from contextlib import (
    closing,
)
from fractions import (
    Fraction,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.data.reading.batch import (
    DataBatch,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.train.prepare.samples import (
    make_stat_input,
)
from deepmd.train.sampling.delivery.batch import (
    next_training_batch,
    normalize_training_batch,
)
from deepmd.train.sampling.delivery.fields import (
    min_pair_dist_requirement,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdData,
    DeepmdDataSystem,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.sampling.plan.group import (
    GroupedDataSystem,
)
from deepmd.train.sampling.plan.probabilities import (
    group_probabilities,
    process_sys_probs,
    system_probabilities,
)
from deepmd.train.sampling.plan.sources import (
    DataSelection,
)
from deepmd.train.schedule.budget import (
    compute_total_numb_batch,
)
from tests.cases.sources.lmdb import (
    training_array,
    write_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)


def _write_system(tmp_path: Path) -> str:
    coord = np.zeros((2, 6))
    coord[:, 3] = [0.5, 2.0]
    box = np.tile(10.0 * np.eye(3).reshape(1, 9), (2, 1))
    return write_system(
        tmp_path,
        np.array([0, 0]),
        [{"coord": coord, "box": box, "numb_copy": np.array([5, 1])}],
    )


def _copy_system(root: Path, copies: np.ndarray) -> DeepmdDataSystem:
    system = write_system(
        root,
        np.array([0]),
        [{"coord": np.array([[0, 0, 0], [1, 0, 0]]), "numb_copy": copies}],
    )
    (root / "nopbc").touch()
    return DeepmdDataSystem([system], batch_size=1)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize(
    ("batch_size", "pass_length", "epoch"), [(1, 6, 2), ("mixed:4", 2, 1)]
)
def test_filter_reaches_last_copy_weighted_draw(
    tmp_path: Path, batch_size: int | str, pass_length: int, epoch: int
) -> None:
    """Both one-frame and mixed batches reach the valid sixth draw."""
    data = DeepmdDataSystem([_write_system(tmp_path)], batch_size)
    requirement = min_pair_dist_requirement(1.0)
    assert requirement is not None
    data.add_data_requirements([requirement])
    # The first five draws select the frame below the distance threshold.
    sampling_rng.seed(0)
    batch = next_training_batch(data, filter_enabled=True)
    expected = [2.0, 2.0] if batch_size == "mixed:4" else [2.0]
    np.testing.assert_array_equal(batch["coord"][:, 3], expected)
    assert data.get_batch_pass_length() == pass_length
    np.testing.assert_array_equal(data.get_epoch_batch_counts(1), [epoch])


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_mixed_batches_preserve_frame_eligibility(tmp_path: Path) -> None:
    """An omitted frame mask retains the source's draws beside a masked source."""
    systems = []
    for index in (0, 1):
        fields = {
            "coord": np.full((2, 3), float(index)),
            "box": np.tile(np.eye(3), (2, 1, 1)),
        }
        if index == 0:
            fields["frame_mask"] = np.zeros(2, dtype=bool)
        systems.append(write_system(tmp_path / str(index), np.array([0]), [fields]))
    sampling_rng.seed(123)
    selection = DataSelection({"systems": systems, "batch_size": "mixed:16"})
    with closing(selection.open(["H"])) as data:
        batch = next_training_batch(data)
        sources = batch.selection.source_index
        assert set(sources) == {0, 1}
        np.testing.assert_array_equal(batch["frame_mask"], sources == 1)
        (sample,) = make_stat_input(data, 1)
        np.testing.assert_array_equal(sample["coord"], np.ones((2, 3)))


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_mixed_batches_preserve_compact_labels(tmp_path: Path) -> None:
    def system(name: str, types: list[int]) -> str:
        fields = {
            "coord": np.zeros((1, len(types) * 3)),
            "box": np.eye(3).reshape(1, 9),
            "label": np.array([[42.0] * types.count(1)]),
        }
        return write_system(tmp_path / name, np.array(types), [fields])

    first = system("first", [0, 1, 0])
    label = DataRequirementItem("label", 1, atomic=True, type_sel=[1])
    second = system("second", [1, 0])
    full = DataRequirementItem(
        "full",
        1,
        atomic=True,
        type_sel=[1],
        source="label",
        output_natoms_for_type_sel=True,
    )
    data = DeepmdDataSystem([first, second], batch_size="mixed:4")
    data.add_data_requirements([label, full])
    sampling_rng.seed(1)
    batch = data.get_batch()
    assert -1 in batch["type"]
    np.testing.assert_array_equal(batch["label"], np.full((4, 1), 42.0))
    np.testing.assert_array_equal(batch["full"], 42.0 * (batch["type"] == 1))

    third = system("third", [1, 1])
    data = DeepmdDataSystem([first, third], batch_size="mixed:4")
    data.add_data_requirements([label])
    sampling_rng.seed(1)
    with pytest.raises(ValueError, match="label has inconsistent extents"):
        data.get_batch()


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_system_batch_boundaries_are_independent_of_set_files(tmp_path: Path) -> None:
    """One shuffled permutation and one source probability cover every split."""
    frames = np.arange(6)
    paths = []
    for split in (6, 3, 1):
        parts = [frames] if split == 6 else np.split(frames, [split])
        sets = [
            {
                "coord": np.repeat(rows[:, None], 3, axis=1),
                "box": np.tile(np.eye(3), (len(rows), 1, 1)),
            }
            for rows in parts
        ]
        paths.append(write_system(tmp_path / str(split), np.array([0]), sets))

    data = DeepmdDataSystem(paths, batch_size=2)
    assert data.nbatches == [3, 3, 3]
    np.testing.assert_allclose(data.sys_probs, [1 / 3] * 3)
    expected = np.random.RandomState(771).permutation(frames).reshape(3, 2)
    for source in range(len(paths)):
        sampling_rng.seed(771)
        for rows in expected:
            batch = data.get_batch(sys_idx=source)
            np.testing.assert_array_equal(batch["fid"], rows)
            np.testing.assert_array_equal(batch["coord"][:, 0], rows)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_epoch_length_excludes_empty_systems(tmp_path: Path) -> None:
    paths = [
        write_system(
            tmp_path / str(size),
            np.array([0]),
            [
                {
                    "coord": np.zeros((size, 3)),
                    "box": np.tile(np.eye(3), (size, 1, 1)),
                    "numb_copy": np.full(size, int(size != 2)),
                }
            ],
        )
        for size in (4, 11, 2)
    ]
    for order in (paths, paths[::-1]):
        data = DeepmdDataSystem(order, batch_size=1)
        assert data.get_batch_pass_length() == 15
        for ranks, expected in ((1, 15), (2, 8), (5, 3)):
            counts = data.get_epoch_batch_counts(ranks)
            assert compute_total_numb_batch(counts, data.epoch_shares) == expected
    mixed = DeepmdDataSystem(paths, "mixed:2", auto_prob_style="prob_uniform")
    np.testing.assert_array_equal(mixed.sys_probs, [0.5, 0.5, 0])
    assert mixed.uniform_sampling_mass == 1
    with pytest.raises(ValueError, match="numb_copy"):
        DeepmdDataSystem(paths, 1, sys_probs=[0, 0, 1])
    with pytest.raises(ValueError, match="numb_copy"):
        DataSelection({"systems": paths[-1:], "batch_size": 1}).open(None)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_decimal_probabilities_at_draw_boundaries(dtype: type) -> None:
    counts = [1, 1, 1, 1]
    for values in ([0.01, 0.29, 0.70], [0.70, 0.29, 0.01]):
        weights = process_sys_probs(np.array([*values, -1], dtype=dtype), counts)
        assert weights[-1] == 0
        assert compute_total_numb_batch(counts, weights) == 100
        grouped = group_probabilities(counts, [*np.array(values, dtype=dtype), None])
        assert grouped[-1] == 0
        assert compute_total_numb_batch(counts, grouped) == 100
    for share, length in ((0.57, 100), (0.56999, 101)):
        weights = process_sys_probs(np.array([share, -1], dtype=dtype), [57, 1])
        assert compute_total_numb_batch([57, 1], weights) == length
    # The normalized share falls below 0.57 by less than one float32 ULP.
    weights = system_probabilities([10_000_003, 7_543_862])
    assert compute_total_numb_batch([57, 1], weights) == 101
    large = process_sys_probs(np.array([0.6, 0.4], dtype=dtype), [6_000_001, 1])
    assert compute_total_numb_batch([6_000_001, 1], large) == 10_000_002
    thirds = np.array([1 / 3, 2 / 3], dtype=dtype)
    for weights in (system_probabilities([1, 2]), group_probabilities([1, 2], thirds)):
        assert compute_total_numb_batch([20_000_000, 40_000_000], weights) == 60_000_000
        assert compute_total_numb_batch([20_000_000, 40_000_001], weights) == 60_000_002
    below = np.nextafter(dtype(0.93), dtype(0))
    assert (
        compute_total_numb_batch([93, 1], process_sys_probs([below, -1], [93, 1]))
        == 101
    )
    tiny = np.finfo(dtype).eps / 4
    explicit = process_sys_probs(np.array([1, tiny, -1], dtype=dtype), [1, 1, 1])
    assert dtype(explicit[1]) == tiny
    resolved = process_sys_probs([*thirds, -1], [1, 1, 1])
    np.testing.assert_array_equal(np.array(resolved[:2], dtype=dtype), thirds)
    assert resolved[-1] == 0
    assert compute_total_numb_batch([1, 1, 1], resolved) == 3
    predecessor = np.nextafter(dtype(1), dtype(0))
    remainder = process_sys_probs(np.array([predecessor, -1], dtype=dtype), [1, 1])
    assert remainder[1] == 1 - Fraction(str(predecessor))


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_probability_remainder_is_not_rounded_away() -> None:
    assigned = 0.999999999
    shares = group_probabilities([1, 1], [assigned, None])
    assert shares[1] == Fraction(1, 1_000_000_000)
    assert compute_total_numb_batch([1, 1], shares) == 1_000_000_000


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_unassigned_group_with_no_remainder_is_excluded(tmp_path: Path) -> None:
    path = _write_system(tmp_path)
    systems = [DeepmdDataSystem([path], 1) for _ in range(4)]
    group = GroupedDataSystem(systems, [0.01, 0.29, 0.70, None], seed=0)
    assert group.component_probabilities[-1] == 0
    assert group.get_batch_pass_length() == 600
    assert (
        compute_total_numb_batch(group.get_epoch_batch_counts(1), group.epoch_shares)
        == 200
    )


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_group_epoch_and_reader_pass_lengths(tmp_path: Path) -> None:
    """Epochs use source probabilities. Reader passes also include copy weights."""
    path = _write_system(tmp_path)
    first = DeepmdDataSystem([path, path], [1, 2], sys_probs=[0.6, 0.4])
    second = DeepmdDataSystem([path], 1)
    group = GroupedDataSystem([first, second], [0.45, 0.55], seed=0)

    # The first source dominates both counts. Scheduling rounds 2 / (0.6 * 0.45)
    # once. Reading takes 6 / 0.6 draws in the first group, sampled at rate 0.45.
    counts = group.get_epoch_batch_counts(world_size=1)
    np.testing.assert_array_equal(counts, [2, 1, 2])
    np.testing.assert_allclose(group.sys_probs, [0.27, 0.18, 0.55])
    assert compute_total_numb_batch(counts, group.epoch_shares) == 8
    assert group.get_batch_pass_length() == 23

    # Joint probability 0.01 * 0.35 must not round below 0.0035.
    first = DeepmdDataSystem([path, path], 1, sys_probs=[0.35, 0.65])
    group = GroupedDataSystem([first, second], [0.01, 0.99], seed=0)
    assert group.epoch_shares[0] == Fraction(35, 10000)
    assert compute_total_numb_batch([35, 1, 1], group.epoch_shares) == 10000


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("storage", ["npy", "lmdb"])
@pytest.mark.parametrize("distance", [0.699999999, 0.7, 0.700000001])
def test_filter_precedes_geometry_cast(
    tmp_path: Path, storage: str, distance: float
) -> None:
    """All three source distances round to the same float32 coordinate."""
    coord = np.array([[0, 0, 0], [distance, 0, 0]])
    types = np.array([0, 0])
    if storage == "npy":
        (tmp_path / "nopbc").touch()
        path = write_system(tmp_path, types, [{"coord": coord.reshape(1, 6)}])
    else:
        path = write_lmdb(
            tmp_path / "data.lmdb",
            {"nframes": 1, "frame_idx_fmt": "012d", "type_map": ["H"]},
            [{"coords": training_array(coord), "atom_types": training_array(types)}],
        )
    selection = DataSelection(
        {"systems": [path], "batch_size": 1, "min_pair_dist": 0.7}
    )
    with closing(selection.open(["H"], seed=42)) as data:
        data.add_data_requirements(
            [DataRequirementItem("coord", 3, atomic=True, dtype=np.dtype("float32"))]
        )
        keep = distance >= 0.7
        assert data.has_eligible_frame() == keep
        (stats,) = data.iter_stat_batches(0)
        # The second pass also exercises the canonical NPY cache.
        for raw in (stats, data.get_batch(), data.get_batch()):
            assert raw["coord"].dtype == np.float32
            assert raw["pair_margin"].item() == distance / 0.7
            batch = normalize_training_batch(raw, filter_enabled=True)
            assert (batch is not None) == keep


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("valid", [False, True])
def test_filter_reads_a_complete_local_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid: bool
) -> None:
    """A two-frame pass reaches the second draw or exhausts the reader."""
    coord = np.zeros((2, 6))
    coord[:, 3] = [0.1, 2.0 if valid else 0.2]
    box = np.tile(6.0 * np.eye(3).reshape(1, 9), (2, 1))
    system = write_system(tmp_path, np.array([0, 1]), [{"coord": coord, "box": box}])
    data = DeepmdDataSystem([system], batch_size=1, type_map=["O", "H"])
    assert min_pair_dist_requirement(0.0) is None
    requirement = min_pair_dist_requirement(0.5)
    assert requirement is not None
    assert requirement.key == "pair_margin"
    assert requirement.default == 0.5
    assert requirement.source_policy == "derived"
    data.add_data_requirements([requirement])
    assert data.get_batch_pass_length() == 2
    monkeypatch.setattr(sampling_rng, "shuffle", lambda rows: None)
    if valid:
        batch = next_training_batch(data, filter_enabled=True)
        np.testing.assert_array_equal(batch["coord"][:, 3], [2.0])
        assert np.all(batch["pair_margin"] >= 1.0)
    else:
        with pytest.raises(RuntimeError, match=r"task 'test'.*2 consecutive batches"):
            next_training_batch(data, filter_enabled=True, task_key="test")
    assert data.state_dict()["systems"][0]["next_position"] == 2


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_repeated_system_draws_do_not_exhaust_the_filter(tmp_path: Path) -> None:
    """Two rejected draws of the same source do not cover both systems."""
    paths = [
        write_system(
            tmp_path / str(index),
            np.array([0, 0]),
            [
                {
                    "coord": np.array([[0, 0, 0, distance, 0, 0]]),
                    "box": np.eye(3)[None] * 6,
                }
            ],
        )
        for index, distance in enumerate((1.0, 2.0))
    ]
    data = DeepmdDataSystem(paths, batch_size=1)
    requirement = min_pair_dist_requirement(1.00000001)
    assert requirement is not None
    data.add_data_requirements([requirement])
    sampling_rng.seed(2)
    batch = next_training_batch(data, filter_enabled=True)
    assert batch["coord"][0, 3] == 2
    assert [item["pass_number"] for item in data.state_dict()["systems"]] == [2, 1]
    samples = make_stat_input(data, 1, filter_enabled=True)
    assert len(samples) == 1 and samples[0]["coord"][0, 3] == 2
    requirement = min_pair_dist_requirement(1.0)
    assert requirement is not None
    data.add_data_requirements([requirement])
    assert len(make_stat_input(data, 1, filter_enabled=True)) == 2


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_training_filter_preserves_ragged_fields() -> None:
    # Three frames and three nodes require different masks. The zero- and
    # one-atom frames contain no pairs, so both survive.
    data = DataBatch(
        {
            "atype": np.array([0, 1, 1]),
            "coord": np.arange(9).reshape(3, 3),
            "force": np.arange(9).reshape(3, 3),
            "find_force": np.array([True, False, True]),
            "n_node": np.array([2, 0, 1]),
            "fid": [5, 2, 5],
            "energy": np.array([[7.0], [0.0], [0.5]]),
            "find_pair_margin": np.asarray(True),
            "pair_margin": np.array([[0.2], [np.inf], [np.inf]]),
        },
        per_atom_strides={"atype": 1, "coord": 1, "force": 1},
    )
    batch = normalize_training_batch(data, filter_enabled=True)
    assert batch.selection.source_index == 0
    np.testing.assert_array_equal(batch.selection.frame_indices, [2, 5])
    np.testing.assert_array_equal(batch.selection.request_positions, [1, 2])
    np.testing.assert_array_equal(batch["n_node"], [0, 1])
    np.testing.assert_array_equal(batch["atype"], [1])
    np.testing.assert_array_equal(batch["force"], [[6, 7, 8]])
    np.testing.assert_array_equal(batch["find_force"], [False, True])
    np.testing.assert_array_equal(batch["energy"], [[0.0], [0.5]])


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_short_batch_warning_uses_positive_draw_counts(tmp_path: Path) -> None:
    paths = []
    for index, copies in enumerate(([1, 0, 0, 0], [5], [0], [1])):
        paths.append(
            write_system(
                tmp_path / str(index),
                np.array([0]),
                [
                    {
                        "coord": np.zeros((len(copies), 3)),
                        "box": np.tile(np.eye(3), (len(copies), 1, 1)),
                        "numb_copy": np.array(copies),
                    }
                ],
            )
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = DeepmdDataSystem(paths, 4, sys_probs=[0.5, 0.5, 0, 0])
    assert len(caught) == 1
    assert paths[0] in str(caught[0].message)
    assert "numb_copy (1)" in str(caught[0].message)
    assert [len(data.get_batch(sys_idx=i)["coord"]) for i in (0, 1)] == [1, 4]


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_invalid_copy_counts_are_rejected_without_truncation(tmp_path: Path) -> None:
    invalid = [
        np.array([-1.0, 1.0], dtype=np.float64),
        np.array([0.5, 1.0], dtype=np.float64),
        np.array([1.9, 1.0], dtype=np.float32),
        np.array([np.nan, 1.0], dtype=np.float64),
        np.array([np.inf, 1.0], dtype=np.float64),
        np.array([2.0**63, 1.0], dtype=np.float64),
        np.array([True, False], dtype=bool),
        np.array([1 << 63, 1], dtype=np.uint64),
        np.array([-1, 1], dtype=np.int32),
        np.array([2**62, 2**62], dtype=np.int64),
    ]
    for index, copies in enumerate(invalid):
        with pytest.raises(ValueError, match="numb_copy"):
            _copy_system(tmp_path / str(index), copies)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_exact_copy_counts_preserve_multiplicities(tmp_path: Path) -> None:
    """Training and statistics give each stored frame the same multiplicity."""
    cases = [
        (np.array([0.0, 1.0], dtype=np.float64), [1.0]),
        (np.array([2.0, 1.0], dtype=np.float64), [0.0, 0.0, 1.0]),
        (np.array([1.0, 2.0], dtype=np.float32), [0.0, 1.0, 1.0]),
        (np.array([2, 0], dtype=np.uint8), [0.0, 0.0]),
    ]
    for index, (copies, expected) in enumerate(cases):
        data = _copy_system(tmp_path / str(index), copies)
        sampled = np.concatenate(
            [row["coord"][:, 0] for row in make_stat_input(data, 10)]
        )
        drawn = [data.get_batch()["coord"][0, 0] for _ in expected]
        np.testing.assert_array_equal(sampled, expected)
        np.testing.assert_array_equal(np.sort(drawn), expected)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("batch_size", [True, [True]])
def test_batch_size_excludes_booleans(
    tmp_path: Path, batch_size: int | list[int]
) -> None:
    path = write_system(
        tmp_path, np.array([0]), [{"coord": np.ones((1, 3)), "box": np.eye(3)}]
    )
    with pytest.raises(ValueError, match="positive integer"):
        DeepmdDataSystem([path], batch_size)


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_cached_numpy_set_applies_copy_weights_once(tmp_path: Path) -> None:
    sets = [
        {
            "coord": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            "box": np.tile(np.eye(3).reshape(1, 9), (2, 1)),
            "numb_copy": np.array([2, 1]),
        },
        {
            "coord": np.array([[2.0, 0.0, 0.0]]),
            "box": np.eye(3).reshape(1, 9),
            "numb_copy": np.array([0]),
        },
    ]
    write_system(tmp_path, np.array([0]), sets)
    data = DeepmdData(str(tmp_path))

    for _ in range(3):
        batch = data.get_batch(8)
        np.testing.assert_array_equal(np.sort(batch["coord"][:, 0]), [0, 0, 1])


@pytest.mark.cpu_ci
@pytest.mark.usefixtures("preserve_data_rng")
def test_uniform_numpy_counts_whole_system_batches(tmp_path: Path) -> None:
    paths = []
    for index, sizes in enumerate(((1, 5), (2, 8))):
        sets = [
            {
                "coord": np.full((size, 3), index, dtype=np.float64),
                "box": np.tile(np.eye(3).reshape(1, 9), (size, 1)),
            }
            for size in sizes
        ]
        paths.append(
            write_system(
                tmp_path / f"system_{index}",
                np.array([0]),
                sets,
            )
        )
    data = DeepmdDataSystem(paths, [3, 5], auto_prob_style="prob_uniform")
    means = [
        np.mean([data.get_batch(sys_idx=index)["coord"].shape[0] for _ in range(4)])
        for index in range(2)
    ]
    np.testing.assert_allclose(means, [3, 5])
    np.testing.assert_allclose(data.sys_probs * means, [15 / 8, 15 / 8])
    data = DeepmdDataSystem(paths, "mixed:4", auto_prob_style="prob_uniform")
    np.testing.assert_allclose(data.sys_probs, [0.5, 0.5])
    assert data.uniform_sampling_mass == 0.5
    assert data.get_batch()["coord"].shape[0] == 4
