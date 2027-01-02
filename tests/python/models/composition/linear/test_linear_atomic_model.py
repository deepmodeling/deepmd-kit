# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    LinearEnergyModel,
)
from deepmd.dpmodel.composition.terms.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.composition.terms.switch import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from tests.cases.model_inputs.dpa4 import (
    nio_model_config,
)
from tests.python.models.composition.linear.terms import (
    TABLE,
    learned_term,
)


def _energy_model(
    type_map: list[str],
    pairs: tuple[tuple[int, int], ...] = (),
    *,
    descriptor_pairs: tuple[tuple[int, int], ...] = (),
    rcut: float = 3.0,
    env_protection: float = 0.0,
    tebd_input_mode: str = "concat",
    seed: int = 1,
    sel: int = 4,
    dim_case_embd: int = 0,
    mixed_types: bool = True,
) -> DPAtomicModel:
    descriptor = DescrptDPA1(
        rcut,
        0.5,
        sel,
        len(type_map),
        type_map=type_map,
        attn_layer=0,
        exclude_types=list(descriptor_pairs),
        env_protection=env_protection,
        tebd_input_mode=tebd_input_mode,
        seed=seed,
    )
    fitting = InvarFitting(
        "energy",
        len(type_map),
        descriptor.get_dim_out(),
        1,
        type_map=type_map,
        mixed_types=mixed_types,
        dim_case_embd=dim_case_embd,
        seed=seed + 1,
    )
    return DPAtomicModel(
        descriptor, fitting, type_map=type_map, pair_exclude_types=list(pairs)
    )


def test_switched_energies_and_reload(tmp_path: Path) -> None:
    """A one-neighbor row switches with its distance. An empty row stays learned."""
    path = tmp_path / "pairs.txt"
    table = TABLE.copy()
    table[:, 0] *= 10
    np.savetxt(path, np.vstack([[0.0, 10.0, 11.0, 12.0], table, [0.25, 0.0, 0.0, 0.0]]))
    type_map = ["O", "H"]
    learned = _energy_model(type_map, env_protection=0.01)
    pair = PairTabAtomicModel(str(path), rcut=0.3, sel=2, type_map=type_map)
    model = DPZBLLinearEnergyAtomicModel(
        learned, pair, sw_rmin=0.1, sw_rmax=0.25, type_map=type_map
    )
    for invalid in ({"smin_alpha": 0.0}, {"sw_rmax": 0.1}, {"sw_rmin": np.nan}):
        with pytest.raises(ValueError):
            DPZBLLinearEnergyAtomicModel.deserialize({**model.serialize(), **invalid})
    restored = DPZBLLinearEnergyAtomicModel.deserialize(model.serialize())
    distances = np.sort(np.r_[0.0, 1e-5, np.linspace(0.05, 0.3, 10), 0.1, 0.25])
    coord = np.zeros((distances.size, 2, 3))
    coord[:, 1, 1] = distances
    atype = np.zeros(coord.shape[:2], dtype=np.int64)
    nlist = np.full((distances.size, 2, model.get_nsel()), -1, dtype=np.int64)
    nlist[:, 0, 0] = 1
    coord, atype, nlist = map(to_torch_tensor, (coord, atype, nlist))
    inputs = coord, atype, nlist
    dp = learned.forward_atomic(*inputs)["energy"]
    tab = pair.forward_atomic(coord, atype, nlist[..., : pair.get_nsel()])["energy"]
    x = np.clip((distances - 0.1) / 0.15, 0.0, 1.0)
    fraction = x**3 * (10 - 15 * x + 6 * x**2)
    transition = (distances > 0.1) & (distances < 0.25)
    assert torch.all(dp[transition, 0] != 0) and torch.all(tab[transition, 0] != 0)
    fraction = to_torch_tensor(fraction)
    expected = dp.clone()
    expected[:, 0, 0] = fraction * dp[:, 0, 0] + (1 - fraction) * tab[:, 0, 0]
    for candidate in (model, restored):
        torch.testing.assert_close(
            candidate.forward_atomic(*inputs)["energy"],
            expected,
            rtol=1e-12,
            atol=1e-12,
        )

    # The graph contains both orientations. Excluding the pair empties both rows.
    assert expected[0, 0, 0] == 5.0
    for exclusions, index in (([], 0), ([(0, 0)], 1)):
        model.reinit_pair_exclude(exclusions)
        graph = build_bounded_graph(
            coord,
            atype,
            None,
            model.get_rcut(),
            limit=model.get_nsel(),
            edge_dtype=coord.dtype,
            pair_excl=model.pair_excl,
        )
        result = model.forward_common_atomic_graph(graph, atype.ravel())["energy"]
        torch.testing.assert_close(
            result[:, 0],
            expected[:, index, 0].repeat_interleave(2),
            rtol=1e-12,
            atol=1e-12,
        )

    with pytest.raises(ValueError, match="Pair table"):
        restored.change_type_map(["H", "O", "C"])
    assert restored.get_type_map() == type_map
    restored.change_type_map(["H", "O"])
    torch.testing.assert_close(
        restored.forward_atomic(coord, 1 - atype, nlist)["energy"],
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def _switch_model(alpha: float) -> DPZBLLinearEnergyAtomicModel:
    """Make two unit half-pairs compete with a zero learned contribution."""
    learned = _energy_model(["X"], rcut=12.0, sel=2, env_protection=0.01)
    with torch.no_grad():
        for parameter in learned.parameters():
            parameter.zero_()
    pair = PairTabAtomicModel(
        (np.array([0.0, 12.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        rcut=12.0,
        sel=2,
        type_map=["X"],
    )
    return DPZBLLinearEnergyAtomicModel(
        learned, pair, sw_rmin=2.0, sw_rmax=4.0, smin_alpha=alpha, type_map=["X"]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_switch_resolves_neighbor_distance_difference(dtype: torch.dtype) -> None:
    """Differentiate two neighbors separated by one unit in the last place."""
    gap = 2 * torch.finfo(dtype).eps
    model = _switch_model(gap)
    types = to_torch_tensor(np.zeros((1, 3), dtype=np.int64))
    slots = types.new_tensor([[[1, 2]]])
    xyz = torch.zeros((1, 3, 3), dtype=dtype, device=types.device)
    xyz[0, 1, 0] = 3.0
    xyz[0, 2, 1] = 3.0 + gap
    xyz.requires_grad_()
    graph = build_bounded_graph(xyz, types, None, 12.0, 2, edge_dtype=None)
    energies = (
        model.forward_atomic(xyz, types, slots)["energy"][0, 0, 0],
        model.forward_common_atomic_graph(graph, types[0])["energy"][0, 0],
    )
    # At a gap of alpha, the second probability is p=1/(1+e).
    # d sigma / d r2 = p (1 - (r2 - sigma)/alpha) = p squared.
    p = 1 / (1 + np.e)
    expected = xyz.new_zeros(xyz.shape)
    expected[0, 1, 0] = -15 / 16 * (1 - p**2)
    expected[0, 2, 1] = -15 / 16 * p**2
    expected[0, 0] = -expected[0, 1:].sum(0)
    for energy in energies:
        (gradient,) = torch.autograd.grad(energy, xyz)
        torch.testing.assert_close(energy, energy.new_tensor(0.5))
        torch.testing.assert_close(
            gradient, expected, rtol=0, atol=8 * torch.finfo(dtype).eps
        )


def test_switch_image_virial_and_adjoint() -> None:
    """A pair of opposite self images strains without exerting a net force."""
    model = _switch_model(0.5)
    types = to_torch_tensor(np.array([[0]], dtype=np.int64))
    xyz = torch.zeros(
        (1, 1, 3), dtype=torch.float64, device=types.device, requires_grad=True
    )
    cell = xyz.new_tensor([[[1, 2, 2], [-8, 4, 0], [-4, -8, 10]]])
    strain = torch.eye(3, dtype=xyz.dtype, device=xyz.device, requires_grad=True)
    graph = build_bounded_graph(
        xyz @ strain.T, types, cell @ strain.T, 12.0, 2, edge_dtype=xyz.dtype
    )
    energy = model.forward_common_atomic_graph(graph, types[0])["energy"].sum()
    scale = xyz.new_tensor(-0.75, requires_grad=True)
    force, virial = torch.autograd.grad(
        -scale * energy, (xyz, strain), create_graph=True
    )
    # Each image is at the switch midpoint. Under strain its distance
    # changes by the outer product of its displacement divided by 3 Å.
    axis = cell[0, 0]
    expected = (15 / 16) * torch.outer(axis, axis) / 3
    torch.testing.assert_close(energy, xyz.new_tensor(0.5))
    torch.testing.assert_close(force, torch.zeros_like(force))
    torch.testing.assert_close(virial, scale * expected)
    (gradient,) = torch.autograd.grad(force.sum() + virial.square().sum(), scale)
    torch.testing.assert_close(gradient, 2 * scale * expected.square().sum())


def test_select_case_with_a_fixed_table(tmp_path: Path) -> None:
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE)
    types = ["O", "H"]
    pair = PairTabAtomicModel(str(path), rcut=0.02, sel=2, type_map=types)
    learned = _energy_model(types, dim_case_embd=2)
    model = LinearEnergyAtomicModel([learned, pair], type_map=types, weights="sum")
    model.set_case_embd(1)
    torch.testing.assert_close(
        learned.fitting_net.case_embd, learned.fitting_net.case_embd.new_tensor([0, 1])
    )
    with pytest.raises(ValueError, match="case index"):
        model.set_case_embd(2)
    torch.testing.assert_close(
        learned.fitting_net.case_embd, learned.fitting_net.case_embd.new_tensor([0, 1])
    )


class TestLinearWeights(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    def test_linear_weights(self) -> None:
        type_map = ["foo", "bar"]
        inputs = tuple(
            map(to_torch_tensor, (self.coord_ext, self.atype_ext, self.nlist))
        )
        models = []
        for seed in (1, 2):
            ds = DescrptDPA1(
                self.rcut, self.rcut_smth, sum(self.sel), self.nt, seed=seed
            )
            ft = InvarFitting(
                "energy",
                self.nt,
                ds.get_dim_out(),
                1,
                mixed_types=ds.mixed_types(),
                seed=seed,
            )
            models.append(DPAtomicModel(ds, ft, type_map=type_map))
        for invalid in (False, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "weight at index 1"):
                LinearEnergyAtomicModel(
                    models, type_map=type_map, weights=[1.0, invalid]
                )
        first, second = [model.forward_atomic(*inputs)["energy"] for model in models]
        for weights, expected in (
            ("mean", (first + second) / 2),
            ("sum", first + second),
            ([0.3, 0.7], 0.3 * first + 0.7 * second),
        ):
            atomic = LinearEnergyAtomicModel(
                models=models, type_map=type_map, weights=weights
            )
            torch.testing.assert_close(
                atomic.forward_atomic(*inputs)["energy"], expected
            )
            if weights == "sum":
                provider = FixedNeighbors(
                    self.coord_ext, self.atype_ext, self.nlist, self.mapping
                )
                model = LinearEnergyModel(atomic_model_=atomic)
                model.restore_neighborhood(True)
                lower = forward_graph(
                    model,
                    inputs[0].reshape(self.nf, self.nall, 3)[:, : self.nloc],
                    inputs[1][:, : self.nloc],
                    neighbor_list=provider,
                )
                torch.testing.assert_close(lower["atom_energy"], expected)
                torch.testing.assert_close(lower["energy"], expected.sum(axis=1))


def test_compression_checks_all_terms_before_building_tables() -> None:
    types = ["H"]
    terms = [_energy_model(types, tebd_input_mode=mode) for mode in ("strip", "concat")]
    model = LinearEnergyAtomicModel(terms, type_map=types, weights="sum")
    with pytest.raises(RuntimeError, match="strip"):
        model.enable_compression(0.5)
    assert not any(term.descriptor.compress for term in terms)
    shared = LinearEnergyAtomicModel([terms[0], terms[0]], type_map=types)
    shared.enable_compression(0.5)
    assert terms[0].descriptor.compress


def test_nested_embeddings_follow_the_first_learned_term() -> None:
    types = ["O", "H"]
    first = _energy_model(types[::-1])
    inner = LinearEnergyAtomicModel([first], type_map=types, atom_exclude_types=[1])
    outer = LinearEnergyAtomicModel(
        [inner, learned_term(types, seed=5)], type_map=types
    )
    coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], [2.5, 0, 0]]])
    atype = np.array([[0, 1, 0]])
    coord, atype = map(to_torch_tensor, (coord, atype))
    graph = build_neighbor_graph(coord, atype, None, outer.get_rcut())
    expected = first.forward_common_embedding_graph(graph, 1 - atype.ravel())
    for model in (outer, LinearEnergyAtomicModel.deserialize(outer.serialize())):
        width, _ = model.get_embedding_spec(torch, coord.dtype)
        assert width == expected["descriptor"].shape[1]
        actual = model.forward_common_embedding_graph(graph, atype.ravel())
        for key in ("descriptor", "atomic_feature"):
            torch.testing.assert_close(actual[key], expected[key])
        torch.testing.assert_close(
            actual["structural_feature"],
            expected["atomic_feature"][[0, 2]].sum(0, keepdims=True),
        )


def test_full_graph_child_cutoffs() -> None:
    """Each term must see the same edges as a search at its own cutoff."""
    type_map = ["O", "H"]
    short = _energy_model(type_map, rcut=1.2)
    long = _energy_model(type_map, rcut=3.5, seed=2)
    for model in (short, long):
        # A zero switching function alone cannot remove a normalized edge.
        model.descriptor.se_atten.mean[..., 0] = 0.3
    total = LinearEnergyAtomicModel([short, long], type_map=type_map, weights="sum")
    coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], [2.5, 0, 0]]])
    atype = np.array([[0, 1, 0]])
    coord, atype = map(to_torch_tensor, (coord, atype))

    def energy(model: DPAtomicModel | LinearEnergyAtomicModel) -> torch.Tensor:
        graph = build_neighbor_graph(coord, atype, None, model.get_rcut())
        return model.forward_common_atomic_graph(graph, atype.ravel())["energy"]

    torch.testing.assert_close(
        energy(total), energy(short) + energy(long), rtol=1e-12, atol=1e-12
    )


def test_child_statistics(tmp_path: Path) -> None:
    """A shared cache distinguishes pair masks and type orders."""
    type_map = ["O", "H"]
    parent = LinearEnergyAtomicModel(
        [
            _energy_model(type_map, ((0, 1),)),
            _energy_model(type_map),
            _energy_model(type_map, descriptor_pairs=((0, 1),)),
            _energy_model(["H", "O"]),
        ],
        type_map=type_map,
        pair_exclude_types=[(1, 1)],
    )
    references = [
        _energy_model(type_map, ((0, 1), (1, 1))),
        _energy_model(type_map, ((1, 1),)),
        _energy_model(type_map, ((0, 1), (1, 1))),
        _energy_model(["H", "O"], ((0, 0),)),
    ]

    def sample() -> list[dict]:
        return [
            {
                "coord": to_torch_tensor(
                    np.array([[[0.0, 0, 0], [1.2, 0, 0], [0.0, 1.4, 0]]])
                ),
                "atype": to_torch_tensor(np.array([[0, 1, 1]])),
            }
        ]

    parent.compute_or_load_stat(
        sample,
        DirectoryCache(str(tmp_path), "a"),
        compute_or_load_out_stat=False,
        preset_observed_type=type_map,
    )
    for child, ref in zip(parent.models, references, strict=True):
        rows = sample()
        if ref.get_type_map() != type_map:
            rows[0]["atype"] = 1 - rows[0]["atype"]
        ref.compute_or_load_stat(
            lambda rows=rows: rows,
            compute_or_load_out_stat=False,
            preset_observed_type=type_map,
        )
        torch.testing.assert_close(
            child.descriptor.get_stat_mean_and_stddev(),
            ref.descriptor.get_stat_mean_and_stddev(),
        )


def test_linear_graph_requires_compatible_neighborhoods(tmp_path: Path) -> None:
    """A bounded component cannot truncate an analytical full-cutoff term."""
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE)
    inputs = {"type_map": ["Ni", "O"], "rcut": 4.0, "sel": [8]}
    full = InnerPotentialAtomicModel(**inputs)
    compatible = LinearEnergyAtomicModel(
        [full, InnerPotentialAtomicModel(**inputs)], type_map=["Ni", "O"], weights="sum"
    )
    assert compatible.uses_full_neighbors()
    assert not compatible.supports_native_spin()
    mixed = LinearEnergyAtomicModel(
        [full, PairTabAtomicModel(str(path), rcut=0.02, sel=8, type_map=["Ni", "O"])],
        type_map=["Ni", "O"],
        weights="sum",
    )
    with pytest.raises(ValueError, match="full neighbor list"):
        LinearEnergyModel(atomic_model_=mixed)


def _learned(dim: int, default: list[float] | None) -> DPAtomicModel:
    config = nio_model_config()
    config["fitting_net"].update(numb_fparam=dim, default_fparam=default)
    return build(config).atomic_model


def test_composition_frame_parameters() -> None:
    """Only children consuming frame parameters constrain their common default."""
    first = _learned(1, [1.0])
    with pytest.raises(ValueError, match="fparam dimension"):
        LinearEnergyAtomicModel(
            [first, _learned(2, None)], type_map=["Ni", "O"], weights="sum"
        )
    for default in ([1.0], [0.0], None):
        model = LinearEnergyAtomicModel(
            [first, _learned(1, default)], type_map=["Ni", "O"], weights="sum"
        )
        shared = default == [1.0]
        assert model.has_default_fparam() is shared
        assert model.get_default_fparam() == ([1.0] if shared else None)


def test_incompatible_intensive_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Linear combinations require consistent intensive or extensive outputs."""
    first = InnerPotentialAtomicModel(type_map=["Ni", "O"], rcut=4.0)
    second = InnerPotentialAtomicModel(type_map=["Ni", "O"], rcut=4.0)
    monkeypatch.setattr(second, "get_intensive", lambda: True)
    with pytest.raises(ValueError, match="intensive and extensive"):
        LinearEnergyAtomicModel([first, second], type_map=["Ni", "O"], weights="sum")


class TestChangeTypeMap(unittest.TestCase):
    def test_missing_submodel_type_raises_validation_error(self) -> None:
        """Unsupported common types should produce an actionable ValueError."""
        with self.assertRaisesRegex(
            ValueError,
            r"contains types \['bar'\].*not supported by submodel type_map \['foo'\]",
        ):
            LinearEnergyAtomicModel(
                models=[_energy_model(["foo"])],
                type_map=["foo", "bar"],
                weights="sum",
            )

    def test_rejected_element_keeps_every_child_in_order(self) -> None:
        types = ["Ni", "O"]
        model = LinearEnergyModel(
            models=[
                InnerPotentialAtomicModel(type_map=types, rcut=r) for r in (6.0, 4.0)
            ],
            type_map=types,
            weights="sum",
        )
        x = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        atype = np.array([[0, 0]])
        x, atype = map(to_torch_tensor, (x, atype))
        before = forward_graph(model, x, atype)["energy"]
        with self.assertRaisesRegex(ValueError, "cutoff"):
            model.change_type_map(["O", "Ni", "Cs"])
        self.assertEqual(model.get_type_map(), types)
        torch.testing.assert_close(
            forward_graph(model, x, atype)["energy"], before, rtol=0, atol=0
        )

    def test_rejected_transfer_preserves_predictions(self) -> None:
        types = ["O", "H"]
        target = ["H", "O", "C"]
        source = LinearEnergyModel(
            models=[_energy_model(target), _energy_model(target, sel=5)],
            type_map=target,
            weights="sum",
        )
        coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        atype = np.array([[0, 1, 1]])
        coord, atype = map(to_torch_tensor, (coord, atype))
        for mixed, message in ((True, "statistics"), (False, "per-element")):
            parts = [_energy_model(types), _energy_model(types, mixed_types=mixed)]
            model = LinearEnergyModel(models=parts, type_map=types, weights="sum")
            before = forward_graph(model, coord, atype)["energy"]
            with self.assertRaisesRegex(ValueError, message):
                model.change_type_map(target, source if mixed else None)
            for child in parts:
                self.assertEqual(child.descriptor.get_type_map(), types)
                self.assertEqual(child.fitting_net.get_type_map(), types)
            torch.testing.assert_close(
                forward_graph(model, coord, atype)["energy"], before, rtol=0, atol=0
            )

    def test_rebuilds_submodel_type_mappings(self) -> None:
        """Runtime type IDs must follow the submodels after a map change."""
        submodels = [
            _energy_model(["bar", "foo"]),
            _energy_model(["bar", "foo"]),
        ]
        model = LinearEnergyAtomicModel(
            models=submodels,
            type_map=["foo", "bar"],
            weights="sum",
        )

        # Reorder existing species and add a third species.
        new_type_map = ["bar", "foo", "baz"]
        model.change_type_map(new_type_map)
        coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        atype = np.array([[0, 1, 2]], dtype=np.int64)
        nlist = np.full((1, 3, model.get_nsel()), -1, dtype=np.int64)
        nlist[0, :, 0] = [1, 0, 1]
        coord, atype, nlist = map(to_torch_tensor, (coord, atype, nlist))

        actual = model.forward_atomic(coord, atype, nlist)["energy"]
        expected = sum(
            child.forward_common_atomic(coord, atype, nlist)["energy"]
            for child in submodels
        )
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main(warnings="ignore")
