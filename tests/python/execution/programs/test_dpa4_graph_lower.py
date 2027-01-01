# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 graph routing, derivative parity, persistence and dynamic export."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.checkpoint import (
    read,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition import (
    EnergyModel,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.communication import (
    HostExchange,
)

from ....cases.data.exchange import (
    _self_comm_dict,
)
from ....cases.data.periodic import (
    periodic_geometry,
)
from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.models.native_spin import (
    build_response_model,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...support.dpa4_parity import (
    message_sensitive_descriptor,
)
from ...support.tracing import (
    graph_example,
    graph_shapes,
    trace_graph,
)


def _make_message_sensitive_model(device: torch.device) -> EnergyModel:
    """Activate zero-initialized residuals so that energies depend on edges."""
    model = build(dpa4_model_config()).to(device)
    model.atomic_model.descriptor = message_sensitive_descriptor(model.get_descriptor())
    return model


@pytest.mark.native_cpu_ci
def test_dpa4_exchange_border_op_self_communication() -> None:
    """A self exchange updates four-dimensional ghost features from their owners."""
    block = build(dpa4_model_config()).get_descriptor().blocks[0]
    nlocal, nghost = 4, 3
    n, d, c = nlocal + nghost, 4, 5
    owners = torch.tensor([1, 0, 2], dtype=torch.int32, device="cpu")
    comm = _self_comm_dict(owners, nlocal)
    x = torch.arange(n * d * c, dtype=torch.float64).reshape(n, d, 1, c)
    x.requires_grad_(True)
    x_in = x.detach().clone()
    out = block._exchange_features(x, HostExchange(comm))
    assert out.shape == (n, d, 1, c)
    torch.testing.assert_close(out[:nlocal], x_in[:nlocal])  # owned untouched
    for gi, owner in enumerate(owners):
        torch.testing.assert_close(out[nlocal + gi], x_in[int(owner)])
    (gradient,) = torch.autograd.grad(out.sum(), x)
    expected = torch.zeros_like(x)
    expected[:nlocal] = 1
    expected.index_add_(0, owners, torch.ones_like(x[nlocal:]))
    torch.testing.assert_close(gradient, expected)


class TestDpa4GraphLower:
    def setup_method(self) -> None:
        self.device = env.DEVICE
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
        from deepmd.dpmodel.tasks import (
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
