# SPDX-License-Identifier: LGPL-3.0-or-later
"""Measure compact fitting routes on the deployment GPU at freeze time.

The native operator groups run sizes into bands with a common routing rule
and kernel wave counts. Measure both ends of each band. If their winners
differ, bisect the band to locate the change. Compare interleaved replays
first and check candidates with sustained runs for each sampled composition.
A table records only departures from the native rules and applies only on
devices with a matching fingerprint.

A charge head can have different layer widths from the energy head and
therefore needs a separate measurement. It replaces the energy head in the
benchmark, which runs the same fitting kernels at the same node counts.
Heads with identical network keys share a table.
"""

from __future__ import (
    annotations,
)

import dataclasses
import logging
import math
import statistics
import time
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.cache import (
    BoundedCache,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.execution.kernels.fitting.graph import (
        FittingArguments,
        FittingLayout,
    )
    from deepmd.execution.programs.contract import (
        CanonicalRoute,
    )

log = logging.getLogger(__name__)

#: First word of the native fitting route table.
ROUTE_TABLE_MAGIC = 0x52545431
#: Force per-layer kernels or defer to the native routing rules.
PER_LAYER = -1
RULES = 0
#: Relative tolerance for comparing replay times.
TIE = 0.01
#: Synthetic bulk density in atoms per Å³.
DENSITY = 0.176
#: Each system depends only on this seed and its size.
SEED = 20261018
#: Untiled operators reuse the final interval beyond the largest measured run.
MAX_RUN_NODES = 131_072
#: Node count per block of a tiled grid.
BLOCK = 32
#: Upper bound on the number of atom types in synthetic systems.
SYNTHETIC_TYPES = 3
#: Several captures sample variation in graph memory placement.
STAGE_CAPTURES = (1, 2, 4)
STAGE_REPLAYS = 3
WARMUP_REPLAYS = 2
#: Distances from the gain threshold for early stopping after each stage.
STAGE_MARGINS = (0.04, 0.015)
#: Short replays use more timing samples per capture.
SHORT_STAGE_REPLAYS = 9
SHORT_REPLAY_MS = 2.0
#: Warm up each route separately before timing its sustained replays.
LEAD_IN_MS = 500.0
LEAD_IN_CHUNK_MS = 50.0
#: Minimum count and target duration of a sustained run.
TRAIN_REPLAYS = 9
TRAIN_MS = 100.0
#: Alternate the capture order to limit sensitivity to clock drift.
TRAIN_CAPTURES = 2


@dataclasses.dataclass(frozen=True)
class _Workload:
    """Measurement shared by the fitting networks of a compact route.

    A block preparation function identifies the surrounding operator and
    acts only on the benchmark copy. An independent head uses ``None``.
    """

    device: torch.device
    fingerprint: tuple[int, ...]
    largest: int
    prepare_block: Callable[[Any], Callable[..., Any]] | None


_ROUTE_TABLES: BoundedCache[tuple[_Workload, tuple], tuple[int, ...]] = BoundedCache()
# Tracing reads the fingerprint recorded by the tuner without querying CUDA.
_FINGERPRINTS: dict[int, tuple[int, ...]] = {}


def network_key(fitting: Any) -> tuple | None:
    """Return the key of a fitting network in the route tables.

    Parameters
    ----------
    fitting : Any
        The fitting network: an energy fitting or the charge network
        of a long-range module.

    Returns
    -------
    tuple or None
        Input width, hidden widths, identity residuals and activation code, or
        ``None`` for a network the fused operator cannot evaluate.
    """
    from deepmd.execution.kernels.fitting.graph import (
        fitting_layout,
    )

    layout = fitting_layout(fitting)
    return None if isinstance(layout, str) else _layout_key(layout)


def _layout_key(layout: FittingLayout) -> tuple:
    from deepmd.execution.kernels.fitting.graph import (
        hidden_width,
    )

    return (
        int(layout.hidden[0].w.shape[0]),
        tuple(hidden_width(layer.w, layout.activation) for layer in layout.hidden),
        tuple(int(layer.resnet) for layer in layout.hidden),
        layout.activation,
    )


def _encode_table(
    fingerprint: tuple[int, ...], bounds: list[int], choices: list[int]
) -> tuple[int, ...]:
    """Pack the native header, inclusive interval bounds and route codes."""
    return (ROUTE_TABLE_MAGIC, *fingerprint, len(choices), *bounds, *choices)


def _fingerprint(device: torch.device) -> tuple[int, ...]:
    """Return the fingerprint that a table measured on ``device`` carries."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _FINGERPRINTS:
        _FINGERPRINTS[index] = tuple(
            int(v) for v in torch.ops.deepmd.graph_fitting_route_fingerprint(index)
        )
    return _FINGERPRINTS[index]


def _workload(
    route: CanonicalRoute, *, fingerprint: tuple[int, ...] | None = None
) -> _Workload:
    """Resolve the engine's run bound and benchmark for the selected device.

    The engine supplies a maximum run size and a block preparation function.
    DPA4C measures the head inside its first compact block. An engine returning
    ``None`` for the function measures the head alone on synthetic descriptor
    rows. Direct calls to the native routed operator can also force a choice.

    Measurements are shared by device, fingerprint, run bound, preparation
    function and network key. These identify the available fitting kernels
    and the run sizes they serve. The sampled block also depends on the
    descriptor cutoff, type count, spin and pair potential. Those properties
    do not partition the cache, so a reused table describes the original
    samples only. Tracing reads the cached fingerprint without querying CUDA.
    """
    from deepmd.execution.kernels.fitting.graph import (
        node_tile,
    )

    assert route.parts is not None and route.engine is not None
    assert route.device is not None
    if fingerprint is None:
        fingerprint = _fingerprint(route.device)
    largest, prepare_block = route.engine.fitting_workload(
        route.parts.learned.descriptor, node_tile(), MAX_RUN_NODES
    )
    return _Workload(route.device, fingerprint, largest, prepare_block)


def fitting_routes(route: CanonicalRoute) -> list[list[int]]:
    """Return measured tables in the compact operator's network order.

    An empty table leaves the corresponding network to the operator's
    routing rules. Tracing reads only measurements for the selected device,
    workload and run bound.
    """
    networks = route.fitting_networks
    if not networks:
        return []
    assert route.device is not None
    fingerprint = _FINGERPRINTS.get(route.device.index)
    if not _ROUTE_TABLES or fingerprint is None:
        return [[] for _ in networks]
    workload = _workload(route, fingerprint=fingerprint)
    return [
        list(_ROUTE_TABLES.get((workload, network_key(network)), ()))
        for network in networks
    ]


def _bulk_graph(rcut: float, node_count: int, device: torch.device) -> Any:
    """Return the canonical graph of a periodic bulk system of ``node_count`` atoms.

    The atoms occupy ``node_count`` sites, drawn at random, of a simple cubic
    lattice of ``ceil(node_count ** (1/3))`` sites per side in a periodic box
    of the density :data:`DENSITY`, each displaced by up to 0.1 Å. The density
    is uniform, every atom has the full neighbourhood of the bulk, and the
    nearest distances stay near the site spacing. The edges are all pairs
    within ``rcut``, the periodic images of a box smaller than ``2 * rcut``
    included, an atom's own images among them: the ghost-free canonical graph
    that LAMMPS gives ``node_count`` local atoms. They are sorted by bond
    length, as the LAMMPS builder writes the rows.
    """
    from deepmd.execution.neighbor.canonical_graph import (
        canonical_graph_from_pairs,
    )
    from deepmd.execution.neighbor.vesin.search import (
        VesinNeighborSearch,
    )

    generator = torch.Generator(device=device).manual_seed(SEED + node_count)
    side = math.ceil(node_count ** (1.0 / 3.0))
    length = (node_count / DENSITY) ** (1.0 / 3.0)
    sites = torch.randperm(
        side**3, dtype=torch.int64, device=device, generator=generator
    )[:node_count]
    cells = torch.stack((sites // side**2, sites // side % side, sites % side), dim=-1)
    positions = (cells.to(torch.float64) + 0.5) * (length / side)
    positions += 0.1 * (
        2.0
        * torch.rand(
            positions.shape, dtype=torch.float64, device=device, generator=generator
        )
        - 1.0
    )
    box = torch.eye(3, dtype=torch.float64, device=device) * length
    center, source, vector = VesinNeighborSearch().compute(
        positions, box, rcut, return_vectors=True
    )
    order = torch.argsort(torch.linalg.vector_norm(vector, dim=-1), stable=True)
    n_node = torch.tensor([node_count], dtype=torch.int64, device=device)
    # The sampled operator omits atomic virials and needs no source CSR.
    return canonical_graph_from_pairs(
        center[order],
        source[order],
        vector[order],
        n_node,
        node_count,
        with_source_csr=False,
    )


class _RouteBench:
    """Compare candidate routes for the engine's synthetic workload."""

    def __init__(
        self,
        route: CanonicalRoute,
        workload: _Workload,
        fitting: Any,
        atom_bias: torch.Tensor,
    ) -> None:
        import copy

        from deepmd.execution.kernels.fitting.graph import (
            fitting_operator_arguments,
        )

        assert route.parts is not None
        descriptor = route.parts.learned.descriptor
        device = workload.device
        self.fitting = copy.deepcopy(fitting).to(device).eval()
        self.network = fitting_operator_arguments(self.fitting)
        self.atom_bias = atom_bias.to(device)
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(SEED)
        self.types = min(SYNTHETIC_TYPES, int(descriptor.get_ntypes()))
        self.atype = torch.randint(
            0, self.types, (workload.largest,), device=device, generator=self.generator
        )
        self.fingerprint = workload.fingerprint
        self.samples = 0
        self.checked = 0
        self.overturned = 0
        self.replays = 0

    def _inputs(self, node_count: int) -> tuple:
        raise NotImplementedError

    def _evaluate(self, inputs: tuple, table: list[int]) -> Any:
        raise NotImplementedError

    def _compositions(self, inputs: tuple) -> list[tuple]:
        return [inputs]

    def _capture(
        self, inputs: tuple, choices: list[int], rotation: int
    ) -> dict[int, Any]:
        """Return a captured CUDA graph of the operator on ``inputs`` per route.

        The routes are captured in the order of ``choices`` rotated by
        ``rotation``, so that over the captures of a sample no route keeps one
        place in the shared memory pool.
        """
        stream = torch.cuda.Stream(self.device)
        graphs: dict[int, Any] = {}
        # The graphs of one sample share one memory pool; they replay one at a
        # time on one stream, and nothing reads their outputs.
        pool = None
        shift = rotation % len(choices)
        for choice in choices[shift:] + choices[:shift]:
            table = list(_encode_table(self.fingerprint, [], [choice]))

            def call(table: list[int] = table) -> Any:
                return self._evaluate(inputs, table)

            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                call()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured, pool=pool, stream=stream):
                call()
            pool = captured.pool()
            graphs[choice] = captured
        for captured in graphs.values():
            for _ in range(WARMUP_REPLAYS):
                captured.replay()
        torch.cuda.synchronize(self.device)
        return graphs

    def _replay(
        self, graphs: dict[int, Any], replays: int, times: dict[int, list[float]]
    ) -> None:
        """Append the times of ``replays`` alternating replays of every route."""
        choices = list(graphs)
        events = []
        for replay in range(replays):
            shift = replay % len(choices)
            for choice in choices[shift:] + choices[:shift]:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                graphs[choice].replay()
                end.record()
                events.append((choice, begin, end))
        torch.cuda.synchronize(self.device)
        for choice, begin, end in events:
            times[choice].append(begin.elapsed_time(end))
        self.replays += replays * len(choices)

    def winner(self, node_count: int, rule: int, choices: list[int]) -> int:
        """Choose one route for this run size.

        A candidate must beat the rule by more than the gain threshold
        across interleaved captures. A positive first stage requires at
        least one more stage. During bisection two alternatives to the
        rule compete directly in sustained runs.
        """
        if len(choices) == 1:
            return choices[0]
        self.samples += 1
        inputs = self._inputs(node_count)
        if rule not in choices:
            first, second = choices
            return self._faster_on_trains(inputs, first, second)
        # Select the replay count and warm up before collecting samples.
        graphs = self._capture(inputs, choices, 0)
        short = self._replay_ms(graphs[choices[0]]) < SHORT_REPLAY_MS
        replays = SHORT_STAGE_REPLAYS if short else STAGE_REPLAYS
        self._replay(graphs, replays, {choice: [] for choice in choices})
        del graphs
        rivals = [choice for choice in choices if choice != rule]
        gains: dict[int, list[float]] = {choice: [] for choice in rivals}
        captures = 0
        for stage, count in enumerate(STAGE_CAPTURES):
            for _ in range(count):
                graphs = self._capture(inputs, choices, captures)
                captures += 1
                times: dict[int, list[float]] = {choice: [] for choice in choices}
                self._replay(graphs, replays, times)
                del graphs
                medians = {choice: statistics.median(v) for choice, v in times.items()}
                for choice in rivals:
                    gains[choice].append(medians[rule] / medians[choice] - 1.0)
            candidates = _rank_candidates(gains, stage)
            if candidates is not None:
                return self._departure(inputs, rule, candidates)
        raise RuntimeError("Fitting route sampling exhausted the capture schedule.")

    def _departure(self, inputs: tuple, rule: int, candidates: list[int]) -> int:
        """Accept the first candidate within ``TIE`` of the rule on every composition.

        Count a reversal when the leading candidate fails this check.
        """
        if not candidates:
            return rule
        self.checked += 1
        for candidate in candidates:
            if all(
                self._train_gain(nodes, rule, candidate) >= -TIE
                for nodes in self._compositions(inputs)
            ):
                self.overturned += candidate != candidates[0]
                return candidate
        self.overturned += 1
        return rule

    def _faster_on_trains(self, inputs: tuple, first: int, second: int) -> int:
        """Choose the second route only for a positive mean gain over compositions."""
        self.checked += 1
        gains = [
            self._train_gain(nodes, first, second)
            for nodes in self._compositions(inputs)
        ]
        return second if statistics.mean(gains) > 0.0 else first

    def _train_gain(self, inputs: tuple, incumbent: int, rival: int) -> float:
        """Return the median relative gain over alternating capture orders."""
        gains = []
        for capture in range(TRAIN_CAPTURES):
            graphs = self._capture(inputs, [incumbent, rival], capture)
            order = (incumbent, rival) if capture % 2 == 0 else (rival, incumbent)
            times = {choice: self._train_ms(graphs[choice]) for choice in order}
            del graphs
            gains.append(times[incumbent] / times[rival] - 1.0)
        return statistics.median(gains)

    def _train_ms(self, graph: Any) -> float:
        """Estimate the repeat count during warmup and return the median time in ms."""
        replay_ms = self._replay_ms(graph)
        chunk = max(1, math.ceil(LEAD_IN_CHUNK_MS / replay_ms))
        lead_in_ms, lead_in = replay_ms, 1
        while lead_in_ms < LEAD_IN_MS:
            lead_in_ms += self._replay_ms(graph, chunk)
            lead_in += chunk
        count = max(TRAIN_REPLAYS, math.ceil(TRAIN_MS * lead_in / lead_in_ms))
        events = []
        for _ in range(count):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graph.replay()
            end.record()
            events.append((begin, end))
        torch.cuda.synchronize(self.device)
        self.replays += lead_in + count
        return statistics.median([begin.elapsed_time(end) for begin, end in events])

    def _replay_ms(self, graph: Any, count: int = 1) -> float:
        """Return the time, in ms, of ``count`` consecutive replays of ``graph``."""
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            graph.replay()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop)


class _BlockBench(_RouteBench):
    """Replay a fitting inside the selected engine's compact bulk operator."""

    def __init__(
        self,
        route: CanonicalRoute,
        workload: _Workload,
        fitting: Any,
        atom_bias: torch.Tensor,
    ) -> None:
        import copy

        super().__init__(route, workload, fitting, atom_bias)
        assert route.parts is not None and workload.prepare_block is not None
        learned, pair_potential = route.parts
        device = workload.device
        self.rcut = float(learned.descriptor.get_rcut())
        self.one_type = torch.zeros_like(self.atype)
        self.descriptor = copy.deepcopy(learned.descriptor).to(device).eval()
        self.operator = workload.prepare_block(self.descriptor)
        self.pair_table = (
            None if pair_potential is None else pair_potential.pair_table.to(device)
        )
        self.spin = None
        if getattr(self.descriptor, "spin", None) is not None:
            moments = torch.randn(
                workload.largest, 3, device=device, generator=self.generator
            )
            self.spin = moments / torch.linalg.vector_norm(
                moments, dim=-1, keepdim=True
            )

    def _inputs(self, node_count: int) -> tuple[Any, torch.Tensor, Any]:
        """Return the graph, the types and the moments of one run size."""
        graph = _bulk_graph(self.rcut, node_count, self.device)
        spin = None if self.spin is None else self.spin[:node_count]
        return graph, self.atype[:node_count], spin

    def _compositions(self, inputs: tuple) -> list[tuple]:
        """Compare uniform and sampled compositions when the model has several types."""
        graph, atype, spin = inputs
        one_type = (graph, self.one_type[: atype.shape[0]], spin)
        return [one_type] if self.types == 1 else [one_type, inputs]

    def _evaluate(self, inputs: tuple, table: list[int]) -> Any:
        graph, atype, spin = inputs
        return self.operator(
            self.descriptor,
            self.fitting,
            graph,
            atype,
            self.atom_bias,
            spin,
            self.pair_table,
            fitting_routes=table,
        )


class _FittingBench(_RouteBench):
    """Measure an independent fitting head on identical rows for every replay."""

    def _inputs(self, node_count: int) -> tuple:
        generator = torch.Generator(device=self.device).manual_seed(SEED)
        x = torch.randn(
            node_count,
            self.network.weights[0].shape[0],
            device=self.device,
            generator=generator,
            dtype=torch.float32,
        )
        seed = torch.ones(node_count, dtype=torch.float64, device=self.device)
        return x, self.atype[:node_count], seed

    def _evaluate(self, inputs: tuple, table: list[int]) -> Any:
        x, types, seed = inputs
        net = self.network
        return torch.ops.deepmd.graph_fitting_energy_gradient.routed(
            x.clone(),
            types,
            net.weights,
            net.biases,
            net.residuals,
            net.head_weight,
            net.head_bias,
            self.atom_bias.double(),
            net.activation,
            seed,
            x.shape[0],
            net.transposed,
            table,
        )


def _rank_candidates(gains: dict[int, list[float]], stage: int) -> list[int] | None:
    """Rank gains above their noise bound, or request another sampling stage.

    An improvement must exceed both the tie tolerance and half of its
    observed range. The first stage can only reject candidates. Later
    stages continue while any gain lies close to its acceptance boundary.
    """
    medians = {key: statistics.median(values) for key, values in gains.items()}
    margins = {
        key: medians[key] - max(TIE, 0.5 * (max(values) - min(values)))
        for key, values in gains.items()
    }
    admitted = [key for key, margin in margins.items() if margin > 0]
    if stage < len(STAGE_MARGINS) and (
        (stage == 0 and admitted)
        or any(abs(margin) <= STAGE_MARGINS[stage] for margin in margins.values())
    ):
        return None
    return sorted(admitted, key=medians.__getitem__, reverse=True)


def _choices(
    device: torch.device, network: FittingArguments, node_count: int
) -> list[int]:
    from deepmd.execution.kernels.fitting.graph import (
        SWIGLU,
    )

    fused = torch.ops.deepmd.graph_fitting_route_choices(
        device.index, network.weights, node_count, network.activation
    )
    return fused if network.activation == SWIGLU else [PER_LAYER, *fused]


def _measure(
    bench: _RouteBench, network: FittingArguments, largest: int
) -> tuple[list[int], list[int]]:
    """Return the inclusive upper bounds and the choices of the measured intervals.

    The intervals cover the run sizes up to ``largest``; the last one extends
    beyond it.
    """
    from deepmd.execution.kernels.fitting.graph import (
        hidden_width,
    )

    device = bench.device
    din = network.weights[0].shape[0]
    width = hidden_width(network.weights[0], network.activation)
    bounds = torch.ops.deepmd.graph_fitting_route_bands(
        device.index, width, din, largest, network.activation
    )
    intervals: list[tuple[int, int, int]] = []
    low = 1
    for high in bounds:
        rule = torch.ops.deepmd.graph_fitting_route_rule(
            network.weights, high, network.activation
        )
        choices = _choices(device, network, high)
        if rule not in choices:
            choices.append(rule)
        first = bench.winner(low, rule, choices)
        last = first if high == low else bench.winner(high, rule, choices)
        # The bisection resolves the crossover to a 32-node block. Tiled
        # grids stay fixed within each block. Whole-row SwiGLU panels can
        # change there, so a tie between endpoints favors the rules.
        lo, hi = math.ceil(low / BLOCK), math.ceil(high / BLOCK)
        if first != last and lo == hi:
            first = last = rule if rule in (first, last) else last
        if first == last:
            intervals.append((high, first, rule))
        else:
            # The winner changes inside the band: bisect over the blocks for
            # the last block that the first winner serves.
            while hi - lo > 1:
                middle = (lo + hi) // 2
                if bench.winner(BLOCK * middle, rule, [first, last]) == first:
                    lo = middle
                else:
                    hi = middle
            intervals.append((BLOCK * lo, first, rule))
            intervals.append((high, last, rule))
        low = high + 1
    # Keep the native rule when it agrees with the measurement. Its
    # occupancy queries can also trigger lazy loading of the fused kernels.
    merged: list[tuple[int, int]] = []
    for high, route, rule in intervals:
        choice = RULES if route == rule else route
        if merged and merged[-1][1] == choice:
            merged[-1] = (high, choice)
        else:
            merged.append((high, choice))
    return [high for high, _ in merged[:-1]], [choice for _, choice in merged]


def _tune_network(
    route: CanonicalRoute,
    workload: _Workload,
    fitting: Any,
    atom_bias: torch.Tensor,
) -> None:
    """Measure the routes of one selected fitting network.

    A no-op for a network and device whose table is already measured in this
    process, or when the device has no fused shape for the whole network.
    """
    from deepmd.execution.kernels.fitting.graph import (
        fitting_layout,
    )

    layout = fitting_layout(fitting)
    if isinstance(layout, str):
        return
    key = _layout_key(layout)
    if (workload, key) in _ROUTE_TABLES:
        return
    weights = [layer.w for layer in layout.hidden]
    device, largest = workload.device, workload.largest
    if not any(
        torch.ops.deepmd.graph_fitting_route_choices(
            device.index, weights, nodes, layout.activation
        )
        for nodes in (1, largest)
    ):
        return
    start = time.perf_counter()
    # The neighbor search and timing events use the current CUDA device.
    # Select the deployment device that owns the sample positions.
    with torch.cuda.device(device), torch.no_grad():
        benchmark = _FittingBench if workload.prepare_block is None else _BlockBench
        bench = benchmark(route, workload, fitting, atom_bias)
        bounds, choices = _measure(bench, bench.network, largest)
    _ROUTE_TABLES[(workload, key)] = _encode_table(
        workload.fingerprint, bounds, choices
    )
    log.info(
        "Tuned fitting routes for width %d on %s in %.1f s (%d samples, %d intervals).",
        key[1][0],
        torch.cuda.get_device_name(device),
        time.perf_counter() - start,
        bench.samples,
        len(choices),
    )
    log.debug(
        "Fitting route measurement used %d replays and %d sustained comparisons "
        "with %d reversals. Interval bounds %s, choices %s.",
        bench.replays,
        bench.checked,
        bench.overturned,
        bounds,
        choices,
    )


def tune_fitting_routes(
    model: torch.nn.Module,
    level: int,
    device: torch.device,
    *,
    route: CanonicalRoute,
) -> None:
    """Measure the fitting routes of a compact energy model on ``device``.

    The routes of the energy fitting and, for a long-range module that the
    fused long-range operator evaluates, of its charge network are measured
    one network at a time. A no-op for a model that does not take a fused
    fitting-routed canonical operator.

    Parameters
    ----------
    model : torch.nn.Module
        The model about to be frozen.
    level : int
        The ``DP_TRITON_INFER`` level, which the measurement does not read.
    device : torch.device
        Target supplied by the autotuner. The compact route carries its
        resolved CUDA index for both measurement and tracing.
    route : CanonicalRoute
        Compact execution plan of the deployment snapshot.
    """
    del level, device
    from deepmd.execution.bindings.vacuum import (
        fused_atom_bias,
    )

    if not route.fitting_networks:
        return
    assert route.parts is not None
    workload = _workload(route)
    learned = route.parts.learned
    for fitting in route.fitting_networks:
        bias = (
            fused_atom_bias(model.atomic_model, learned)
            if fitting is learned.fitting_net
            else fitting.bias_atom_e[:, 0].detach()
        )
        _tune_network(route, workload, fitting, bias)
