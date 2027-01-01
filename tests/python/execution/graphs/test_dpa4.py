# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
)
from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.checkpoint import (
    read,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
)
from deepmd.dpmodel.descriptor.dpa4.network import (
    block,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.execution.binding.compact import (
    evaluate_canonical,
    evaluate_canonical_graph,
    trace_canonical_graph,
)
from deepmd.execution.geometry.compact import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.geometry.layout import (
    CanonicalInputs,
)
from deepmd.execution.kernels.dpa4 import (
    selection,
)
from deepmd.execution.runtime.precision import (
    parameter_gradient_scope,
    supports_block_kernels,
    validation_policy,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.schedule.precision import (
    validation_settings,
)
from tests.cases.compositions.native_spin import (
    build_response_model,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa4 import (
    THREE_BLOCK_CONFIG,
    dpa4_model_config,
    message_sensitive_descriptor,
    three_block_model,
)
from tests.python.execution.graph_inputs.dpa4_weights import (
    RuntimeFrame,
)
from tests.python.execution.graph_inputs.periodic import (
    compact_graph,
    neighbor_graph,
    periodic_images,
    with_guards,
)
from tests.python.execution.graph_inputs.periodic_frames import (
    _CUDA,
    _SIDE,
    _assert_close,
    _frame,
)
from tests.python.execution.kernels.dpa4.model.inputs import (
    selected,
)
from tests.support.execution.tracing import (
    graph_example,
    graph_shapes,
    trace_graph,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.dpmodel.composition.evaluation.selection import (
        EnergyModel,
    )
    from deepmd.execution.exchange.local import (
        BorderPlan,
    )


def _evaluate(
    model: torch.nn.Module,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    moment: torch.Tensor | None,
    plan: BorderPlan | None = None,
) -> dict[str, torch.Tensor]:
    """The compact canonical lower of a graph with the per-atom virial."""
    charge_spin = torch.tensor(
        [[1.0, 2.0]], dtype=torch.float64, device=default_device()
    )
    border = (
        {}
        if plan is None
        else {
            "communicator": plan.communicator,
            "halo_send": plan.send_nodes,
            "halo_swaps": plan.swaps,
        }
    )
    return evaluate_canonical(
        model,
        atype,
        graph.n_node,
        graph.n_local,
        graph.source,
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        do_atomic_virial=True,
        spin=moment,
        charge_spin=charge_spin,
        **border,
    )


@pytest.mark.cuda_ci
@_CUDA
@pytest.mark.parametrize("variant", ["plain", "spin", "zbl"])
def test_compact_lower_matches_graph_lower(variant: str) -> None:
    """The compact lower reproduces the graph lower on the same edges."""
    model = three_block_model(variant, device=default_device())
    points, atype = _frame(40, seed=7)
    images, owner, _ = periodic_images(points, _SIDE, model.get_rcut(), "self")
    neighbor = neighbor_graph(images, 40, model.get_rcut(), owner)
    moment = None
    if variant == "spin":
        generator = torch.Generator(device="cpu").manual_seed(13)
        moment = torch.randn(40, 3, generator=generator).to(default_device())
    reference = GraphInputs(
        neighbor,
        atype,
        spin=moment,
        charge_spin=torch.tensor(
            [[1.0, 2.0]], dtype=torch.float64, device=default_device()
        ),
    ).evaluate(model, {}, do_atomic_virial=True)
    result = _evaluate(
        model, canonical_graph_from_neighbor_graph(neighbor), atype, moment
    )
    keys = ["energy", "atom_energy", "force", "virial", "atom_virial"]
    if variant == "spin":
        keys.append("force_mag")
    for key in keys:
        _assert_close(result[key], reference[key])


@pytest.mark.cuda_ci
@_CUDA
@pytest.mark.parametrize("variant", ["plain", "spin"])
@pytest.mark.parametrize("swaps", ["self", "lammps"])
def test_halo_rows_match_the_folded_frame(variant: str, swaps: str) -> None:
    """Fold halo forces and atomic virials onto their owners and compare with the periodic graph."""
    model = three_block_model(variant, device=default_device())
    owned = 48
    points, atype = _frame(owned, seed=17)
    cut = model.get_rcut()
    rows, owner, plan = periodic_images(points, _SIDE, cut, swaps)
    assert rows.shape[0] > owned
    moment = halo_moment = None
    if variant == "spin":
        generator = torch.Generator(device="cpu").manual_seed(19)
        moment = torch.randn(owned, 3, generator=generator).to(default_device())
        halo_moment = moment[owner]
    reference = _evaluate(model, compact_graph(rows, owned, cut, owner), atype, moment)
    result = _evaluate(
        model,
        with_guards(compact_graph(rows, owned, cut), 5),
        atype[owner],
        halo_moment,
        plan,
    )
    _assert_close(result["energy"], reference["energy"])
    _assert_close(result["virial"], reference["virial"])
    _assert_close(result["atom_energy"][:owned], reference["atom_energy"])
    torch.testing.assert_close(result["mask"][:owned], reference["mask"])
    assert not result["atom_energy"][owned:].any()
    assert not result["mask"][owned:].any()
    keys = ["force", "atom_virial"] + (["force_mag"] if variant == "spin" else [])
    for key in keys:
        value = result[key].reshape(rows.shape[0], -1)
        folded = value.new_zeros(owned, value.shape[1]).index_add_(0, owner, value)
        _assert_close(folded, reference[key].reshape(owned, -1))


@pytest.mark.cuda_ci
@_CUDA
def test_canonical_csr_reuses_endpoint_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    """A padded compact graph supplies both endpoint orders to the DPA4.5 blocks."""
    from unittest.mock import (
        patch,
    )

    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )
    from deepmd.execution.kernels.dpa4 import (
        topology,
    )

    monkeypatch.setenv("DP_CUDA_INFER", "2")
    monkeypatch.setenv("DP_TRITON_INFER", "2")
    monkeypatch.setenv("DP_AMP_INFER", "0")
    config = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": THREE_BLOCK_CONFIG["type_map"],
            "descriptor": {"sel": 40, "seed": 3},
            "fitting_net": {"seed": 3},
        }
    )
    model = three_block_model("plain", config, device=default_device())
    points, atype = _frame(24, seed=7)
    graph = with_guards(compact_graph(points, 24, model.get_rcut()), 53)
    with patch.object(topology, "edge_csr", wraps=topology.edge_csr) as sort:
        expected = _evaluate(model, graph, atype, None)
        assert sort.called
        from functools import (
            partial,
        )

        monkeypatch.setattr(
            selection,
            "select_functions",
            partial(selection.select_functions, canonical=True),
        )
        sort.reset_mock()
        actual = _evaluate(model, graph, atype, None)
        sort.assert_not_called()
    assert expected["force"].abs().max() > 1e-6
    for key in ("energy", "force", "virial", "atom_virial"):
        _assert_close(actual[key], expected[key])


@pytest.mark.cuda_ci
@_CUDA
def test_checkpointed_block_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """A block's history and exchanged rows survive local recomputation."""
    from unittest.mock import (
        patch,
    )

    from deepmd.dpmodel.descriptor.dpa4.network import (
        block,
    )

    config = copy.deepcopy(THREE_BLOCK_CONFIG)
    config["descriptor"].update(l_schedule=[2, 2, 2], block_attn_res="dependent")
    monkeypatch.setenv("DP_ACT_INFER", "0")
    model = three_block_model("plain", config, device=default_device())
    points, atype = _frame(36, seed=47)
    rows, owner, plan = periodic_images(points, _SIDE, model.get_rcut(), "lammps")
    graph = with_guards(compact_graph(rows, 36, model.get_rcut()), 3)
    with patch.object(block, "checkpoint", wraps=block.checkpoint) as checkpoint:
        expected = _evaluate(model, graph, atype[owner], None, plan)
        checkpoint.assert_not_called()
        monkeypatch.setenv("DP_ACT_INFER", "1")
        actual = _evaluate(
            three_block_model("plain", config, device=default_device()),
            graph,
            atype[owner],
            None,
            plan,
        )
        checkpoint.assert_called()
    assert torch.count_nonzero(expected["force"]) > 0
    for key in ("energy", "force", "virial", "atom_virial"):
        _assert_close(actual[key], expected[key])


def _spin_branch(
    *,
    add_chg_spin_ebd: bool = True,
    descriptor_precision: str = "float32",
    fitting_precision: str = "float32",
) -> dict:
    """Compact single-block DPA4.5 v20261111 branch for canonical tracing checks."""
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    config = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": THREE_BLOCK_CONFIG["type_map"],
            "descriptor": {
                "rcut": 3.0,
                "sel": 40,
                "channels": 16,
                "n_radial": 8,
                "l_schedule": [1],
                "mixing_layers": [1],
                "focus_dim": 16,
                "add_chg_spin_ebd": add_chg_spin_ebd,
                "random_gamma": False,
                "precision": descriptor_precision,
                "seed": 3,
            },
            "fitting_net": {
                "neuron": [16],
                "precision": fitting_precision,
                "seed": 3,
            },
        }
    )
    if not add_chg_spin_ebd:
        config["descriptor"].pop("default_chg_spin", None)
    return config


def _cpu_canonical_inputs(
    rcut: float,
) -> tuple[CanonicalInputs, dict[str, torch.Tensor]]:
    points = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]], dtype=torch.float64
    )
    types = torch.tensor([0, 1, 2], dtype=torch.int64)
    moments = points.float() * 0.5
    charge = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    graph = compact_graph(points, 3, rcut, torch.arange(3))
    inputs = CanonicalInputs.from_graph(
        graph, atype=types, spin=moments, charge_spin=charge
    )
    return inputs, dict(inputs.named_tensors())


@pytest.mark.parametrize(
    ("second_chg_spin", "weights", "second_fitting_precision"),
    [(True, "sum", "float32"), (False, [0.3, 0.7], "float64")],
)
def test_composite_dpa4_native_spin_canonical_trace(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
    second_chg_spin: bool,
    weights: str | list[float],
    second_fitting_precision: str,
) -> None:
    """Multi-DPA4 native-spin compositions trace through the generic canonical lower."""
    from deepmd.execution.kernels.matching import compact as contract
    from deepmd.execution.kernels.matching.compact import (
        CanonicalStatus,
        resolve_canonical_lower,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    monkeypatch.setattr(contract, "supports_exchange", lambda device: True)
    first = _spin_branch(add_chg_spin_ebd=True, fitting_precision="float32")
    second = _spin_branch(
        add_chg_spin_ebd=second_chg_spin,
        fitting_precision=second_fitting_precision,
    )
    config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, second],
        "weights": weights,
    }
    model = three_block_model("spin", config, device=default_device()).cpu().eval()
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.SELECTED
    assert route.evaluator == "graph"

    inputs, named = _cpu_canonical_inputs(model.get_rcut())
    with kernel_target(nvidia_target, trace_levels={}):
        expected = evaluate_canonical_graph(
            model, route, inputs, do_atomic_virial=False
        )
        traced = trace_canonical_graph(
            model,
            named,
            route=route,
            do_atomic_virial=False,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
        actual = traced(*named.values())
    torch.testing.assert_close(actual, expected)

    # Mixed FP32/FP64 descriptor composition stays on the generic fallback graph.
    fp64_config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, _spin_branch(descriptor_precision="float64")],
        "weights": "sum",
    }
    fp64_model = (
        three_block_model("spin", fp64_config, device=default_device()).cpu().eval()
    )
    assert (
        resolve_canonical_lower(fp64_model, device=nvidia_target).status
        is CanonicalStatus.FALLBACK
    )


def test_canonical_trace_preserves_fp64_condition_precision(
    monkeypatch: pytest.MonkeyPatch,
    nvidia_target: torch.device,
) -> None:
    """Live and traced canonical calls both pass FP64 charge_spin to descriptors."""
    from deepmd.execution.kernels.matching import compact as contract
    from deepmd.execution.kernels.matching.compact import (
        CanonicalStatus,
        resolve_canonical_lower,
    )
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    monkeypatch.setattr(contract, "supports_exchange", lambda device: True)
    model = (
        three_block_model("spin", _spin_branch(), device=default_device()).cpu().eval()
    )
    descriptor = model.get_descriptor()
    monkeypatch.setattr(descriptor, "has_additive_spin_energy", lambda: True)
    seen_dtypes: list[torch.dtype | None] = []
    original = descriptor.call_graph

    def record_dtype(*args: object, **kwargs: object) -> object:
        charge_spin = kwargs.get("charge_spin")
        seen_dtypes.append(None if charge_spin is None else charge_spin.dtype)
        return original(*args, **kwargs)

    monkeypatch.setattr(descriptor, "call_graph", record_dtype)
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.SELECTED
    inputs, named = _cpu_canonical_inputs(model.get_rcut())
    with kernel_target(nvidia_target, trace_levels={}):
        expected = evaluate_canonical_graph(
            model, route, inputs, do_atomic_virial=False
        )
        traced = trace_canonical_graph(
            model,
            named,
            route=route,
            do_atomic_virial=False,
            tracing_mode="symbolic",
            _allow_non_fake_inputs=True,
        )
        actual = traced(*named.values())
    assert seen_dtypes == [torch.float64, torch.float64]
    torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("kernel_device")
class TestDPA4RuntimeFeatures(RuntimeFrame):
    def test_activation_checkpoint_matches_eager(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only evaluation with checkpointing enabled recomputes block activations."""
        data = self._weights(mmax=1)

        def evaluate(
            enabled: bool, training: bool, *, recompute: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor]:
            monkeypatch.setenv("DP_ACT_INFER", str(int(enabled)))
            model = DescrptDPA4.deserialize(data).cpu().train(training)
            functions = selected(model)
            positions, *neighbors = self.inputs()
            routes = []
            convolution = next(
                m for m in model.modules() if isinstance(m, SO2Convolution)
            )
            with (
                convolution.register_forward_pre_hook(
                    lambda module, args: routes.append(
                        supports_block_kernels(module.training)
                    )
                ),
                patch.object(block, "checkpoint", wraps=block.checkpoint) as checkpoint,
            ):
                with parameter_gradient_scope():
                    output = model(
                        positions.requires_grad_(), *neighbors, functions=functions
                    )[0]
                assert checkpoint.called is recompute
                (gradient,) = torch.autograd.grad(output.sum(), positions)
            if recompute:
                assert routes == [False, False]
            return output.detach(), gradient

        baseline = evaluate(False, False)
        assert baseline[1].abs().max() > 1e-10
        for training in (False, True):
            actual = evaluate(True, training, recompute=not training)
            torch.testing.assert_close(actual, baseline, rtol=1e-12, atol=1e-14)
        for compiled in (False, True):
            policy = validation_settings(
                {"compiled_infer": True}, enable_compile=compiled
            )
            with validation_policy(policy):
                actual = evaluate(True, False, recompute=not compiled)
            torch.testing.assert_close(actual, baseline, rtol=1e-12, atol=1e-14)
        monkeypatch.setenv("DP_ACT_INFER", "invalid")
        with pytest.raises(ValueError, match="DP_ACT_INFER"):
            selected(DescrptDPA4.deserialize(data))


@pytest.mark.parametrize("enabled", [False, True])
def test_session_activation_checkpointing(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """Each request uses the recomputation policy of the open session."""
    from deepmd import (
        infer,
    )
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )

    model = build(dpa4_model_config()).cpu()
    frames = AtomicFrames(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.3], [0.3, 1.1, 0.5]], [0, 1, 1]
    )
    monkeypatch.setenv("DP_ACT_INFER", str(int(enabled)))
    with infer.open_session(model, device="cpu") as session:
        session.prepare(outputs=("energy",))
        monkeypatch.setenv("DP_ACT_INFER", "invalid")
        with patch.object(block, "checkpoint", wraps=block.checkpoint) as checkpoint:
            session.predict(frames, outputs=("force",))
            assert checkpoint.called is enabled
    with pytest.raises(ValueError, match="DP_ACT_INFER"):
        infer.open_session(model, device="cpu")


def _make_message_sensitive_model(device: torch.device) -> EnergyModel:
    """Activate zero-initialized residuals so that energies depend on edges."""
    model = build(dpa4_model_config()).to(device)
    model.atomic_model.descriptor = message_sensitive_descriptor(model.get_descriptor())
    return model


class TestDpa4GraphLower:
    def setup_method(self) -> None:
        self.device = default_device()
        self.coord, self.atype, cell = periodic_geometry(
            [0, 0, 0, 1, 1, 1], self.device
        )
        self.box = cell.flatten(1)

    def test_requires_full_neighborhood(self) -> None:
        """DPA4 cannot opt into selection-limited neighborhoods."""
        model = build(dpa4_model_config()).to(self.device).eval()
        descriptor = model.atomic_model.descriptor
        with pytest.raises(NotImplementedError, match="full neighbor list"):
            descriptor.select_ranked_neighbors()
        assert not model_uses_bounded_neighbors(model)
        with pytest.raises(NotImplementedError, match="neighbor_list"):
            forward_graph(
                model,
                self.coord,
                self.atype,
                self.box,
                neighbor_list=DefaultNeighborList(),
            )

    @pytest.mark.parametrize("disabled", [None, False, True])
    def test_checkpoint_keeps_all_neighbors(
        self, tmp_path: Path, disabled: bool | None
    ) -> None:
        """A checkpoint's selection count and legacy flag cannot truncate edges."""
        from deepmd.dpmodel.assembly.tasks import (
            TaskModels,
        )

        model = _make_message_sensitive_model(self.device).eval()
        reference = forward_graph(
            model, self.coord, self.atype, self.box, method="dense"
        )
        config = dpa4_model_config()
        config["descriptor"]["sel"] = 1
        state = TaskModels(model, model_params=config).state_dict()
        key = "model.Default.atomic_model.descriptor.graph_lower_disabled"
        assert key not in state
        if disabled is not None:
            state[key] = torch.tensor(disabled)
        path = tmp_path / "model.pt"
        torch.save({"model": state}, path)
        restored = read(path).restore().to(self.device).eval()
        assert not model_uses_bounded_neighbors(restored)
        assert restored.get_sel() == [1]
        neighbors = build_neighbor_graph(
            self.coord, self.atype, self.box, model.get_rcut()
        )
        degree = torch.bincount(neighbors.edge_index[1, neighbors.edge_mask])
        assert 1 < degree.max() <= model.get_nsel()
        actual = forward_graph(restored, self.coord, self.atype, self.box)
        assert actual["force"].abs().max() > 1e-6
        torch.testing.assert_close(
            actual["energy"], reference["energy"], rtol=1e-10, atol=1e-12
        )
        for key in ("force", "virial"):
            torch.testing.assert_close(
                actual[key], reference[key], rtol=1e-8, atol=1e-10
            )

        perturbed_coord = self.coord.clone()
        perturbed_coord[0, 0, 0] += 0.1
        perturbed = forward_graph(restored, perturbed_coord, self.atype, self.box)
        assert (perturbed["energy"] - actual["energy"]).abs().max() > 1e-6

    def test_graph_lower_do_atomic_virial_filtering(self) -> None:
        """Filtering atomic virials leaves every other graph output unchanged."""
        model = _make_message_sensitive_model(self.device).to("cpu")
        model.eval()
        inputs = graph_example(
            model,
            capacity=175,
            nframes=2,
            nloc=7,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )

        full = inputs.evaluate(model, {}, do_atomic_virial=True)
        reduced = inputs.evaluate(model, {}, do_atomic_virial=False)
        assert "atom_virial" in full and "atom_virial" not in reduced
        del full["atom_virial"]
        torch.testing.assert_close(full, reduced, rtol=0, atol=0)


@pytest.mark.parametrize("spin", [False, True])
def test_graph_lower_torch_export(spin: bool) -> None:
    """Trace all physical outputs and replay smaller graphs with dynamic axes."""
    cpu = torch.device("cpu")
    model = (
        build_response_model() if spin else _make_message_sensitive_model(cpu).eval()
    )

    def example(nframes: int, nloc: int, capacity: int | None = None) -> GraphInputs:
        moments = None
        if spin:
            generator = torch.Generator(device="cpu").manual_seed(GLOBAL_SEED)
            moments = 0.1 + torch.rand(
                nframes * nloc, 3, dtype=torch.float64, generator=generator
            )
        return graph_example(
            model,
            capacity=capacity,
            nframes=nframes,
            nloc=nloc,
            dtype=torch.float64,
            device=torch.device("cpu"),
            spin=moments,
        )

    def check(
        program: torch.nn.Module,
        sample: GraphInputs,
        tolerance: float,
        *,
        magnetic: bool,
    ) -> None:
        actual = program(*sample.tensor_args(magnetic=spin))
        expected = sample.evaluate(model, {}, do_atomic_virial=True)
        n_node = sample.graph.n_node
        nframes = n_node.shape[0]
        total_nodes = int(n_node.sum())
        shapes = {
            "atom_energy": (total_nodes, 1),
            "energy": (nframes, 1),
            "force": (total_nodes, 3),
            "virial": (nframes, 9),
            "atom_virial": (total_nodes, 9),
            "mask": (total_nodes,),
        }
        if spin:
            shapes["force_mag"] = (total_nodes, 3)
            shapes["mask_mag"] = (total_nodes, 1)
        assert actual.keys() == shapes.keys()
        for key, shape in shapes.items():
            assert actual[key].shape == shape, key
            assert torch.isfinite(actual[key]).all(), key
        if spin:
            if magnetic:
                assert actual["force_mag"].abs().max() > 1e-6
            else:
                assert not actual["force_mag"].any()
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)

    sample = example(2, 7, 175)
    if spin:
        assert sample.tensor_args(magnetic=spin)[10] is sample.spin
    traced = trace_graph(model, sample, do_atomic_virial=True)
    check(traced, sample, 1e-12, magnetic=spin)
    deployed = torch.export.export(
        traced,
        sample.tensor_args(magnetic=spin),
        dynamic_shapes=graph_shapes(sample),
        strict=False,
        prefer_deferred_runtime_asserts_over_guards=True,
    ).module()
    # Three sites own only oxygen. The fourth makes a nickel atom local.
    check(deployed, example(1, 3), 1e-10, magnetic=False)
    if spin:
        check(deployed, example(1, 4), 1e-10, magnetic=True)
