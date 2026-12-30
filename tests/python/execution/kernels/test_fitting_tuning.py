# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting route decisions under controlled replay times and variation."""

import types
from typing import (
    Any,
)

import pytest
import torch

from deepmd.execution.kernels.fitting.gpu.nv import (
    fitting_routes,
)


def _route_stand_in(
    alternating: dict[int, float | tuple[float, ...]],
    trains: dict[str, dict[int, tuple]],
    type_count: int = 3,
) -> tuple[Any, list[int], list[tuple[str, int]]]:
    """Return a route bench whose timings are those of the given stand-ins.

    ``alternating`` holds the replay time of every route in the alternating
    replays of a sample, one time for every capture or one per capture after
    the untimed round. ``trains`` holds the times of the trains of one route
    at a time, one per capture, for each composition: every node of one type
    (``"one type"``) and the node types of the sample (``"sample"``), drawn
    among ``type_count`` types. The two lists returned with the bench record
    the routes of the alternating replays, the untimed round included, and the
    compositions and routes of the trains, in the order in which the bench
    times them.
    """
    replayed: list[int] = []
    trained: list[tuple[str, int]] = []
    calls = 0

    def replay(graphs: dict, replays: int, times: dict[int, list[float]]) -> None:
        nonlocal calls
        # The first call of a sample is its untimed round, which takes the
        # times of the first capture; call k > 0 times capture k - 1.
        capture = max(calls - 1, 0)
        calls += 1
        for choice in graphs:
            replayed.append(choice)
            value = alternating[choice]
            ms = value[capture] if isinstance(value, tuple) else value
            times[choice].extend([ms] * replays)

    def capture(inputs: tuple, choices: list[int], rotation: int) -> dict:
        nodes = "sample" if bool(inputs[1].any()) else "one type"
        return {choice: (nodes, choice) for choice in choices}

    def train_ms(graph: tuple[str, int]) -> float:
        trained.append(graph)
        nodes, choice = graph
        return remaining[nodes][choice].pop(0)

    remaining = {
        nodes: {choice: list(times) for choice, times in routes.items()}
        for nodes, routes in trains.items()
    }
    bench = object.__new__(fitting_routes._BlockBench)
    bench.samples = bench.checked = bench.overturned = bench.replays = 0
    bench.types = type_count
    bench.one_type = torch.zeros(64, dtype=torch.long)
    bench._inputs = lambda node_count: (None, torch.arange(64) % type_count, None)
    bench._capture = capture
    bench._replay_ms = lambda graph: 5.0
    bench._replay = replay
    bench._train_ms = train_ms
    return bench, replayed, trained


def _alternating_ms(*gains: float) -> tuple[float, ...]:
    """Return per-capture replay times whose gains over 1 ms are ``gains``, in percent."""
    return tuple(1.0 / (1.0 + gain / 100.0) for gain in gains)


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
    bench, replayed, trained = _route_stand_in(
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
    assert len(replayed) == 2 * (1 + captures)
    checked = int(compositions > 0)
    assert (bench.checked, bench.overturned) == (checked, checked - per_layer_wins)
    order = _train_order("one type", rule, per_layer) + _train_order(
        "sample", rule, per_layer
    )
    assert trained == order[: 4 * compositions]


@pytest.mark.parametrize(
    ("gains", "other", "expected", "captures"),
    [
        pytest.param((2, 2, 10, 2, 2, 10, 2), None, "rules", 3, id="high-variance"),
        pytest.param(
            (2.5, 2.5, -6, 2.5, 2.5, -6, 2.5), (2,) * 7, "shape", 7, id="stable-rival"
        ),
        pytest.param(
            (2.2, 2.2, -6, 0, 0, 0, 0),
            (1.9, 2, 2.1, 0, 0, 0, 0),
            "rules",
            7,
            id="unsettled-rival",
        ),
        pytest.param((6,) * 7, (-6,) * 7, "per-layer", 3, id="settled"),
        pytest.param(
            (6, 5, 0, 6, 5, 0, 5), (4,) * 7, "per-layer", 3, id="gain-before-margin"
        ),
    ],
)
def test_candidates_must_exceed_their_own_variation(
    gains: tuple[float, ...],
    other: tuple[float, ...] | None,
    expected: str,
    captures: int,
) -> None:
    """Reject noisy gains, wait for unsettled rivals and rank by median gain."""
    rule, shape, per_layer = 7, 5, fitting_routes.PER_LAYER
    alternating: dict[int, float | tuple[float, ...]] = {rule: 1.0}
    if other is not None:
        alternating[shape] = _alternating_ms(*other)
    alternating[per_layer] = _alternating_ms(*gains)
    level = dict.fromkeys(alternating, (1.0, 1.0))
    bench, replayed, trained = _route_stand_in(
        alternating, {"one type": level, "sample": level}
    )
    winner = {"rules": rule, "per-layer": per_layer, "shape": shape}[expected]
    assert bench.winner(4096, rule, list(alternating)) == winner
    assert len(replayed) == len(alternating) * (1 + captures)
    assert bench.checked == int(winner != rule)
    if winner != rule:
        assert trained == _train_order("one type", rule, winner) + _train_order(
            "sample", rule, winner
        )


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
    bench, _, trained = _route_stand_in(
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
    assert trained == order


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
    bench, _, trained = _route_stand_in(
        {per_layer: 1.0, rule: rule_ms}, {"one type": level, "sample": level}
    )
    expected = per_layer if per_layer_wins else rule
    assert bench.winner(4096, rule, [per_layer, rule]) == expected
    assert len(trained) == 4 * compositions


def test_equal_margin_requires_another_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rival must clear the stage margin to finish early."""
    monkeypatch.setattr(fitting_routes, "TIE", 0.125)
    monkeypatch.setattr(fitting_routes, "STAGE_MARGINS", (0.25, 0.125))
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (1.0, 1.0), rule: (1.0, 1.0)}
    bench, replayed, _ = _route_stand_in(
        {per_layer: 1.0, rule: 1.25}, {"one type": level, "sample": level}
    )
    assert bench.winner(4096, rule, [per_layer, rule]) == per_layer
    # The untimed round and the captures of the three stages, two routes each.
    assert len(replayed) == 2 * (1 + sum(fitting_routes.STAGE_CAPTURES))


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
    bench = object.__new__(fitting_routes._RouteBench)
    bench.device, bench.replays = torch.device("cuda"), 0
    assert bench._train_ms(types.SimpleNamespace(replay=replay)) == 7.0
    assert calls == bench.replays == 10 + replays


def test_one_element_is_timed_once() -> None:
    """The uniform and sampled compositions coincide for a single element."""
    rule, per_layer = 7, fitting_routes.PER_LAYER
    level = {per_layer: (0.95, 0.95), rule: (1.0, 1.0)}
    bench, _, trained = _route_stand_in(
        {per_layer: 0.95, rule: 1.0}, {"one type": level}, type_count=1
    )
    assert bench.winner(4096, rule, [per_layer, rule]) == per_layer
    assert (bench.checked, bench.overturned) == (1, 0)
    assert trained == _train_order("one type", rule, per_layer)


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
    bench, replayed, trained = _route_stand_in(
        {per_layer: 0.95, shape: 1.0},
        {
            "one type": {per_layer: one_type_ms, shape: (1.0, 1.0)},
            "sample": {per_layer: sample_ms, shape: (1.0, 1.0)},
        },
    )
    expected = shape if second_wins else per_layer
    assert bench.winner(4096, rule, [per_layer, shape]) == expected
    assert (bench.samples, bench.checked, bench.overturned) == (1, 1, 0)
    assert replayed == []
    assert trained == _train_order("one type", per_layer, shape) + _train_order(
        "sample", per_layer, shape
    )
