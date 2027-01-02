# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    DPModel,
    EnergyModel,
)
from deepmd.dpmodel.definition.precision import (
    energy_dtype,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def test_padding_atoms_consistency() -> None:
    """The mean intensive property only includes real atoms in each frame."""
    coord = torch.tensor(
        [
            [[0, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[1, 0, 1], [0, 1, 1], [1, 1, 0]],
        ],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 0, 1], [1, 1, -1]])
    cell = (2.0 * torch.eye(3, dtype=torch.float64)).reshape(1, 9).repeat(2, 1)
    ds = DescrptSeA(2.2, 0.4, [16, 8], seed=1)
    ft = PropertyFittingNet(
        2, ds.get_dim_out(), mixed_types=ds.mixed_types(), intensive=True, seed=2
    )
    model = DPModel(ds, ft, type_map=["foo", "bar"]).cpu().eval()
    name = model.get_var_name()
    result = forward_graph(model, coord, atype, cell)
    for i, size in enumerate((3, 2)):
        single = forward_graph(
            model, coord[i : i + 1, :size], atype[i : i + 1, :size], cell[i : i + 1]
        )
        expected = single[f"atom_{name}"][0].mean(dim=0)
        torch.testing.assert_close(single[name][0], expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(result[name][i], expected, atol=1e-12, rtol=1e-12)


_RCUT = 3.0

_NT = 2


def _make_model() -> EnergyModel:
    ds = DescrptDPA1(
        _RCUT,
        0.5,
        10,
        _NT,
        neuron=[3, 6],
        axis_neuron=2,
        attn=4,
        attn_layer=0,
        attn_dotr=True,
        attn_mask=False,
        activation_function="tanh",
        set_davg_zero=True,
        type_one_side=True,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(default_device())
    ft = InvarFitting(
        "energy",
        _NT,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(default_device())
    return EnergyModel(ds, ft, type_map=["A", "B"]).to(default_device())


class TestGraphRagged:
    def setup_method(self) -> None:
        self.model = _make_model().eval()
        self.device = default_device()
        self.coord = torch.tensor(
            [[0, 0, 0], [0.9, 0, 0], [0, 0.75, 0], [1, 0, 0], [1, 0.5, 1]],
            dtype=interface_dtype(torch),
            device=self.device,
        )
        self.atype = torch.tensor([0, 1, 0, 1, 0], device=self.device)
        counts = self.atype.new_tensor([3, 2])
        # All ordered pairs within the two frames.
        index = self.atype.new_tensor(
            [[0, 1, 0, 2, 1, 2, 3, 4], [1, 0, 2, 0, 2, 1, 4, 3]]
        )
        vectors = self.coord[index[0]] - self.coord[index[1]]
        mask = torch.ones(len(vectors), dtype=torch.bool, device=self.device)
        self.graph = NeighborGraph(counts, index, vectors, mask, n_local=counts)

    @torch.no_grad()
    def test_frame_outputs_match_independent_calls(self) -> None:
        """A ragged graph preserves per-frame energies, forces and virials."""
        ret = GraphInputs(self.graph, self.atype).evaluate(
            self.model, {}, input_precision=self.coord.dtype, do_atomic_virial=True
        )
        assert all(not value.requires_grad for value in ret.values())
        frames = [
            forward_graph(
                self.model,
                self.coord[None, atoms],
                self.atype[None, atoms],
                do_atomic_virial=True,
            )
            for atoms in (slice(0, 3), slice(3, 5))
        ]
        for key in ("atom_energy", "force", "atom_virial"):
            expected = torch.cat([frame[key][0] for frame in frames])
            torch.testing.assert_close(ret[key], expected, rtol=1e-12, atol=1e-12)
        for key in ("energy", "virial"):
            expected = torch.cat([frame[key] for frame in frames])
            torch.testing.assert_close(ret[key], expected, rtol=1e-12, atol=1e-12)

    def test_reduction_with_isolated_nodes(self) -> None:
        """An isolated atom stays in its frame even when the last edge is one-way."""
        counts = self.graph.n_node
        edges = self.atype.new_tensor([[1, 0, 4], [0, 1, 3]])
        vectors = self.coord[edges[0]] - self.coord[edges[1]]

        def predict(
            types: torch.Tensor,
            sizes: torch.Tensor,
            index: torch.Tensor,
            vec: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            graph = NeighborGraph(
                sizes,
                index,
                vec,
                torch.ones_like(index[0], dtype=torch.bool),
                n_local=sizes,
            )
            return evaluate_graph_outputs(self.model, GraphInputs(graph, types))

        batch = predict(self.atype, counts, edges, vectors)
        energies = batch["energy"]
        assert energies.shape == (5, 1)
        assert batch["mask"].all() and torch.isfinite(energies).all()
        by_frame = torch.stack([energies[:3].sum(0), energies[3:].sum(0)])
        torch.testing.assert_close(
            batch["energy_redu"], by_frame, rtol=1e-12, atol=1e-12
        )
        first = predict(self.atype[:3], counts[:1], edges[:, :2], vectors[:2])
        second = predict(self.atype[3:], counts[1:], edges[:, 2:] - 3, vectors[2:])
        expected = torch.cat([first["energy_redu"], second["energy_redu"]])
        torch.testing.assert_close(
            batch["energy_redu"], expected, rtol=1e-12, atol=1e-12
        )

    def test_narrow_types_and_packed_frame_counts(self) -> None:
        """Padding a shorter frame needs a signed sentinel even for unsigned types."""
        expected = forward_graph(
            self.model, self.coord, self.atype, n_node=self.graph.n_node
        )
        packed = forward_graph(
            self.model,
            self.coord,
            self.atype.byte(),
            n_node=self.graph.n_node.to(torch.int8),
        )
        explicit = GraphInputs(self.graph, self.atype.short()).evaluate(
            self.model, {}, input_precision=self.coord.dtype
        )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                packed[key], expected[key], rtol=1e-12, atol=1e-12
            )
            torch.testing.assert_close(
                explicit[key], expected[key], rtol=1e-12, atol=1e-12
            )

    def test_ragged_input_rejects_placeholders_and_invalid_counts(self) -> None:
        """Ragged entries require real atoms and nonnegative counts summing to N."""
        from deepmd.execution.geometry.batch import (
            build_ragged_neighbor_graph,
        )

        coord = self.coord[:3]
        placeholder = torch.tensor([0, -1, 1], dtype=torch.int64, device=self.device)
        counts = torch.tensor([2, 1], dtype=torch.int64, device=self.device)
        with pytest.raises(ValueError, match="real atoms only"):
            forward_graph(self.model, coord, placeholder, n_node=counts)
        with pytest.raises(ValueError, match="real atoms only"):
            build_ragged_neighbor_graph(
                "dense", coord, placeholder, counts, None, _RCUT, None
            )

        real = torch.tensor([0, 1, 0], dtype=torch.int64, device=self.device)
        for bad_counts, message in (
            ([3, -1], "nonnegative frame counts"),
            ([2, 2], "do not sum to 3"),
        ):
            n_node = torch.tensor(bad_counts, dtype=torch.int64, device=self.device)
            with pytest.raises(ValueError, match=message):
                forward_graph(self.model, coord, real, n_node=n_node)
            with pytest.raises(ValueError, match=message):
                build_ragged_neighbor_graph(
                    "dense", coord, real, n_node, None, _RCUT, None
                )

    def test_ragged_input_allows_empty_frames(self) -> None:
        """An empty frame contributes zero energy and virial without shifting later rows."""
        coord = self.coord[:3]
        atype = self.atype[:3]
        counts = torch.tensor([2, 0, 1], dtype=torch.int64, device=self.device)
        actual = forward_graph(
            self.model, coord, atype, n_node=counts, do_atomic_virial=True
        )
        first = forward_graph(
            self.model, coord[None, :2], atype[None, :2], do_atomic_virial=True
        )
        last = forward_graph(
            self.model, coord[None, 2:3], atype[None, 2:3], do_atomic_virial=True
        )
        for key in ("energy", "virial"):
            expected = torch.cat((first[key], torch.zeros_like(first[key]), last[key]))
            torch.testing.assert_close(actual[key], expected, rtol=1e-12, atol=1e-12)
        for key in ("atom_energy", "force", "atom_virial"):
            expected = torch.cat((first[key][0], last[key][0]))
            torch.testing.assert_close(actual[key], expected, rtol=1e-12, atol=1e-12)

    def test_halo_nodes_do_not_contribute_atomic_energy(self) -> None:
        n_local = torch.tensor([2, 1], dtype=torch.int64, device=self.device)
        ret = evaluate_graph_outputs(
            self.model,
            GraphInputs.from_graph(self.graph, self.atype, n_local=n_local),
            do_atomic_virial=True,
        )

        torch.testing.assert_close(
            ret["energy"][[2, 4]],
            torch.zeros_like(ret["energy"][[2, 4]]),
        )
        owned = ret["energy"].to(energy_dtype(torch))
        expected = torch.stack((owned[:2].sum(0), owned[3]))
        torch.testing.assert_close(ret["energy_redu"], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            ret["mask"],
            torch.tensor([1, 1, 0, 1, 0], dtype=torch.int32, device=self.device),
        )

    def test_invariant_to_charge_spin(self) -> None:
        """A descriptor without charge conditioning ignores frame charge and spin."""
        assert self.model.get_descriptor().get_dim_chg_spin() == 0
        inputs = GraphInputs(self.graph, self.atype)
        base = evaluate_graph_outputs(self.model, inputs, do_atomic_virial=True)
        nf = int(self.graph.n_node.shape[0])
        cs = torch.tensor([[1.0, 2.0]] * nf, dtype=torch.float64, device=self.device)
        with_cs = evaluate_graph_outputs(
            self.model, inputs._replace(charge_spin=cs), do_atomic_virial=True
        )
        assert set(base) == set(with_cs)
        for k, v in base.items():
            if v is None:
                assert with_cs[k] is None
            else:
                torch.testing.assert_close(with_cs[k], v, rtol=1e-12, atol=1e-12)
