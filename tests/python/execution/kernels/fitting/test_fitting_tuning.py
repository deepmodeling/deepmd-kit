# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting route decisions under controlled replay times and variation."""

import types
from typing import (
    Any,
)

import pytest
import torch

from tools.kernels import (
    fitting_routes,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


class _TimedRoutes(fitting_routes._BlockBench):
    """Replay fixed alternating and sustained times for each composition."""

    def __init__(
        self,
        alternating: dict[int, float],
        trains: dict[str, dict[int, tuple]],
        type_count: int = 3,
    ) -> None:
        self.alternating = alternating
        self.trains = {
            nodes: {choice: iter(times) for choice, times in routes.items()}
            for nodes, routes in trains.items()
        }
        self.replayed: list[int] = []
        self.trained: list[tuple[str, int]] = []
        self.samples = self.checked = self.overturned = self.replays = 0
        self.types = type_count
        self.one_type = torch.zeros(64, dtype=torch.long)

    def _inputs(self, node_count: int) -> tuple:
        return None, torch.arange(64) % self.types, None

    def _capture(self, inputs: tuple, choices: list[int], rotation: int) -> dict:
        nodes = "sample" if bool(inputs[1].any()) else "one type"
        return {choice: (nodes, choice) for choice in choices}

    def _replay_ms(self, graph: Any, count: int = 1) -> float:
        return 5.0 * count

    def _replay(
        self, graphs: dict, replays: int, times: dict[int, list[float]]
    ) -> None:
        for choice in graphs:
            self.replayed.append(choice)
            times[choice].extend([self.alternating[choice]] * replays)

    def _train_ms(self, graph: tuple[str, int]) -> float:
        self.trained.append(graph)
        nodes, choice = graph
        return next(self.trains[nodes][choice])


def _train_order(nodes: str, rule: int, route: int) -> list[tuple[str, int]]:
    """Return the trains of the two captures of one composition, in their order."""
    return [(nodes, choice) for choice in (rule, route, route, rule)]


@pytest.mark.parametrize(
    ("alternating_ms", "one_type_ms", "sample_ms", "per_layer_wins", "compositions"),
    [
        (1.05, (0.95, 0.95), (0.95, 0.95), False, 0),
        (0.95, (1.00, 1.04), (0.95, 0.95), False, 1),
        (0.97, (0.95, 0.95), (1.02, 1.02), False, 2),
        (0.97, (0.98, 1.03), (1.00, 1.00), True, 2),
    ],
    ids=[
        "slower-alternating",
        "median-beyond-the-tie",
        "slower-sample",
        "median-within-the-tie",
    ],
)
def test_candidate_must_hold_for_both_compositions(
    alternating_ms: float,
    one_type_ms: tuple,
    sample_ms: tuple,
    per_layer_wins: bool,
    compositions: int,
) -> None:
    """Reject a route if its median loss exceeds the tie on either composition."""
    rule, per_layer = 7, fitting_routes.PER_LAYER
    bench = _TimedRoutes(
        {per_layer: alternating_ms, rule: 1.0},
        {
            "one type": {per_layer: one_type_ms, rule: (1.0, 1.0)},
            "sample": {per_layer: sample_ms, rule: (1.0, 1.0)},
        },
    )
    expected = per_layer if per_layer_wins else rule
    assert bench.winner(4096, rule, [per_layer, rule]) == expected
    assert bench.samples == 1
    # The untimed round and the captures of the sample, two routes each.
    captures = 1 if alternating_ms > 1.0 else 3
    assert len(bench.replayed) == 2 * (1 + captures)
    checked = int(compositions > 0)
    assert (bench.checked, bench.overturned) == (checked, checked - per_layer_wins)
    order = _train_order("one type", rule, per_layer) + _train_order(
        "sample", rule, per_layer
    )
    assert bench.trained == order[: 4 * compositions]


def test_candidates_must_exceed_their_own_variation() -> None:
    """Sample uncertain gains and rank admitted routes by median speedup."""
    rank = fitting_routes._rank_candidates
    assert rank({1: [0.06]}, 0) is None
    assert rank({1: [-0.06]}, 0) == []
    assert rank({1: [0.06], 2: [0.02]}, 1) is None
    assert rank({1: [0.02, 0.02, 0.10]}, 1) == []
    assert rank({1: [0.025, 0.025, -0.06], 2: [0.02]}, 2) == [2]
    # The first candidate has a higher median but a smaller margin.
    assert rank({1: [0.06, 0.05, 0.0], 2: [0.04]}, 1) == [1, 2]


@pytest.mark.parametrize(
    ("one_type_ms", "expected"),
    [((1.03, 1.02), None), ((1.03, 1.03, 0.99), 2)],
    ids=["none-holds", "third-holds"],
)
def test_candidates_are_tried_in_gain_order(
    one_type_ms: tuple[float, ...], expected: int | None
) -> None:
    """The candidates of a sample are checked on trains in the order of their gains."""
    rule = 7
    candidates = [fitting_routes.PER_LAYER, 5, 6][: len(one_type_ms)]
    alternating = {choice: 0.95 + 0.01 * i for i, choice in enumerate(candidates)}
    one_type = dict(zip(candidates, ((ms, ms) for ms in one_type_ms), strict=True))
    bench = _TimedRoutes(
        {**alternating, rule: 1.0},
        {
            "one type": {**one_type, rule: (1.0,) * (2 * len(candidates))},
            "sample": {**dict.fromkeys(candidates, (0.97, 0.97)), rule: (1.0, 1.0)},
        },
    )
    winner = rule if expected is None else candidates[expected]
    assert bench.winner(4096, rule, [*reversed(candidates), rule]) == winner
    assert (bench.checked, bench.overturned) == (1, 1)
    tried = candidates if expected is None else candidates[: expected + 1]
    order = [train for c in tried for train in _train_order("one type", rule, c)]
    if expected is not None:
        order += _train_order("sample", rule, winner)
    assert bench.trained == order


@pytest.mark.parametrize(
    ("rule_ms", "rule_train_ms", "per_layer_wins", "compositions"),
    [(1.125, 1.0, False, 0), (1.25, 0.875, True, 2)],
    ids=["gain-at-its-bound", "train-gain-at-the-tie"],
)
def test_strict_gain_bound_and_inclusive_train_tie(
    monkeypatch: pytest.MonkeyPatch,
    rule_ms: float,
    rule_train_ms: float,
    per_layer_wins: bool,
    compositions: int,
) -> None:
    """Require a strict gain for admission and allow a tied loss in replays."""
    monkeypatch.setattr(fitting_routes, "TIE", 0.125)
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (1.0, 1.0), rule: (rule_train_ms, rule_train_ms)}
    bench = _TimedRoutes(
        {per_layer: 1.0, rule: rule_ms}, {"one type": level, "sample": level}
    )
    expected = per_layer if per_layer_wins else rule
    assert bench.winner(4096, rule, [per_layer, rule]) == expected
    assert len(bench.trained) == 4 * compositions


def test_equal_margin_requires_another_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rival must clear the stage margin to finish early."""
    monkeypatch.setattr(fitting_routes, "TIE", 0.125)
    monkeypatch.setattr(fitting_routes, "STAGE_MARGINS", (0.25, 0.125))
    assert fitting_routes._rank_candidates({1: [0.25]}, 1) is None
    assert fitting_routes._rank_candidates({1: [0.25]}, 2) == [1]


@pytest.mark.parametrize(("span_ms", "replays"), [(24.0, 12), (0.5, 9)])
def test_train_excludes_lead_in_and_times_a_median(
    monkeypatch: pytest.MonkeyPatch, span_ms: float, replays: int
) -> None:
    """A 2 ms warmup replay sets the train size. Only timed replays enter the median."""
    monkeypatch.setattr(fitting_routes, "LEAD_IN_MS", 20.0)
    monkeypatch.setattr(fitting_routes, "LEAD_IN_CHUNK_MS", 5.0)
    monkeypatch.setattr(fitting_routes, "TRAIN_MS", span_ms)
    elapsed = 0.0
    calls = 0

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing

        def record(self) -> None:
            self.time = elapsed

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, end: "Event") -> float:
            return end.time - self.time

    def replay() -> None:
        nonlocal calls, elapsed
        calls += 1
        # One probe and three chunks of three replays reach 20 ms.
        # A single outlier separates the median from the arithmetic mean.
        if calls <= 10:
            elapsed += 2.0
        else:
            elapsed += 30.0 if calls == 11 else 7.0

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    class Timer(fitting_routes._RouteBench):
        def __init__(self) -> None:
            self.device = torch.device("cuda")
            self.replays = 0

    bench = Timer()
    assert bench._train_ms(types.SimpleNamespace(replay=replay)) == 7.0
    assert calls == bench.replays == 10 + replays


def test_one_element_is_timed_once() -> None:
    """The uniform and sampled compositions coincide for a single element."""
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (0.95, 0.95), rule: (1.0, 1.0)}
    bench = _TimedRoutes(
        {per_layer: 0.95, rule: 1.0}, {"one type": level}, type_count=1
    )
    assert bench.winner(4096, rule, [per_layer, rule]) == per_layer
    assert (bench.checked, bench.overturned) == (1, 0)
    assert bench.trained == _train_order("one type", rule, per_layer)


@pytest.mark.parametrize(
    ("one_type_ms", "sample_ms", "second_wins"),
    [
        ((1.012, 0.995), (1.0, 1.0), True),
        ((0.995, 0.995), (1.03, 1.03), True),
        ((1.02, 1.02), (0.95, 0.95), False),
        ((1.0, 1.0), (1.0, 1.0), False),
    ],
    ids=["within-range", "mean", "mean-against", "tie"],
)
def test_bisection_uses_mean_gain_across_compositions(
    one_type_ms: tuple, sample_ms: tuple, second_wins: bool
) -> None:
    """Bisection between two alternatives uses only consecutive replays."""
    rule, shape, per_layer = 7, 5, fitting_routes.PER_LAYER
    bench = _TimedRoutes(
        {per_layer: 0.95, shape: 1.0},
        {
            "one type": {per_layer: one_type_ms, shape: (1.0, 1.0)},
            "sample": {per_layer: sample_ms, shape: (1.0, 1.0)},
        },
    )
    expected = shape if second_wins else per_layer
    assert bench.winner(4096, rule, [per_layer, shape]) == expected
    assert (bench.samples, bench.checked, bench.overturned) == (1, 1, 0)
    assert bench.replayed == []
    assert bench.trained == _train_order("one type", per_layer, shape) + _train_order(
        "sample", per_layer, shape
    )
