# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

import deepmd.dpmodel.composition.evaluation.computation as computation
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.expert_merge import (
    check_slot_elements,
    merge_experts,
)
from deepmd.dpmodel.composition.evaluation.participation import (
    element_banks,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    LinearEnergyModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    local_graph,
)
from deepmd.dpmodel.nn.experts.routing import (
    ALL_ELEMENTS,
    ExpertComponent,
    ExpertScenario,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.weights import (
    aligned_finetune_state,
)
from tests.cases.model_inputs.dpa4 import (
    activate_experts,
    expert_geometry,
    expert_inputs,
    expert_model_config,
    hybrid_expert_params,
    jitter_zero_arrays,
    native_spin_config,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.python.models.assembly.experts.expert_weights import (
    set_component_state,
)
from tests.support.training.experts import (
    assert_same_output,
)

TYPE_MAP = ["H", "C", "O"]


# Expert configurations of the descriptor and of the fitting network.
VARIANTS = {
    "full": ({}, {}),
    "descriptor": ({"n_experts": 3}, None),
    "fitting": (None, {"n_experts": 2}),
    "task": (
        {"n_experts": 0, "element": False},
        {"n_experts": 0, "element": False},
    ),
    "element": ({"n_experts": 0}, {"n_experts": 0}),
    "router": ({"n_experts": 4, "element": False}, None),
    "listed": (
        {"n_experts": 2, "element": ["H", "O"], "router": {"dim": 32, "layers": 3}},
        {"n_experts": 2, "element": ["C"]},
    ),
}


COORD, ATYPE, BOX = expert_geometry()


def components(model: BaseModel) -> tuple[ExpertComponent, ExpertComponent]:
    atomic_model = model.atomic_model
    return atomic_model.descriptor, atomic_model.fitting_net


def set_expert_state(
    model: BaseModel, draw: Callable[[torch.Tensor], torch.Tensor | np.ndarray]
) -> None:
    """Replace every expert array and task increment of the model by ``draw(array)``."""
    for component in components(model):
        set_component_state(component, draw)


def randomize_experts(model: BaseModel, seed: int) -> None:
    """Give every expert array and task increment a small random value."""
    rng = np.random.default_rng(seed)
    set_expert_state(model, lambda value: rng.normal(0.0, 0.05, value.shape))


def build_model(
    variant: str | None = None,
    *,
    jitter: bool = False,
    descriptor: dict | None = None,
    **fitting: Any,
) -> BaseModel:
    descriptor_moe, fitting_moe = VARIANTS[variant] if variant else (None, None)
    model = expert_model_config(
        descriptor_moe, fitting_moe, vacuum_ref=fitting.get("vacuum_ref", False)
    )
    model["descriptor"].update(descriptor or {})
    model["fitting_net"].update(fitting)
    data = normalize_model(model)
    data["type"] = "standard"
    model = build(data).cpu().eval()
    assert model.atomic_model.fitting_net.needs_vacuum_descriptor() == bool(
        fitting.get("vacuum_ref")
    )
    if not jitter:
        return model
    # A fresh DPA4 zero-initializes its residual output projections, so its
    # energy would not depend on the geometry at all. Jittering them makes the
    # messages, and with them the expert maps, reach the energy; the expert
    # weights keep the zero start of a fresh model.
    model = (
        BaseModel.deserialize(
            jitter_zero_arrays(model.serialize(), np.random.default_rng(7))
        )
        .cpu()
        .eval()
    )
    set_expert_state(model, torch.zeros_like)
    return model


@torch.no_grad()
def energy(
    model: BaseModel,
    coord: np.ndarray = COORD,
    atype: np.ndarray = ATYPE,
    box: np.ndarray = BOX,
    *,
    key: str = "energy",
    charge_spin: np.ndarray | None = None,
) -> torch.Tensor:
    return forward_graph(
        model,
        torch.from_numpy(coord),
        torch.from_numpy(atype),
        torch.from_numpy(box),
        charge_spin=None if charge_spin is None else torch.as_tensor(charge_spin),
        request=frozenset({key}),
    )[key]


def merged_copy(model: BaseModel, **scenario: Any) -> BaseModel:
    merged = copy.deepcopy(model)
    merge_experts(merged, ExpertScenario(**scenario))
    return merged.cpu().eval()


class TestExpertModel:
    @pytest.mark.parametrize("variant", ["full", "descriptor", "fitting", "task"])
    def test_initial_model_equals_the_plain_model(self, variant: str) -> None:
        # The expert increments vanish at initialization. Its batched matrix
        # products can round differently from the plain dense products.
        np.testing.assert_array_max_ulp(
            energy(build_model(variant)).numpy(),
            energy(build_model()).numpy(),
            maxulp=2,
        )

    @pytest.mark.parametrize("variant", ["full", "listed", "descriptor", "fitting"])
    def test_symmetries_and_serialization(self, variant: str) -> None:
        model = build_model(variant, jitter=True)
        randomize_experts(model, 2)
        reference = energy(model)
        assert torch.abs(reference - energy(build_model(jitter=True))).max() > 1e-3
        # The symmetry checks below are only meaningful while the energy
        # responds to the geometry.
        assert torch.abs(energy(model, 1.3 * COORD) - reference).max() > 1e-6
        rotation, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
        rotated = energy(
            model,
            COORD @ rotation.T,
            ATYPE,
            (BOX.reshape(2, 3, 3) @ rotation.T).reshape(2, 9),
        )
        torch.testing.assert_close(rotated, reference, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(
            energy(model, -COORD), reference, rtol=1e-10, atol=1e-10
        )
        order = np.random.default_rng(5).permutation(6)
        torch.testing.assert_close(
            energy(model, COORD[:, order], ATYPE[:, order]),
            reference,
            rtol=1e-10,
            atol=1e-10,
        )
        restored = BaseModel.deserialize(model.serialize()).cpu().eval()
        assert torch.equal(energy(restored), reference)

    def test_descriptor_requires_declared_increments(self) -> None:
        model = build_model("descriptor")
        randomize_experts(model, 2)
        for name in (
            "blocks.0.ffns.0.so3_linear_1.expert_weight",
            "output_ffn.so3_linear_2.element_weight",
        ):
            record = model.serialize()
            assert record["descriptor"]["@variables"].pop(name).any()
            with pytest.raises(ValueError, match=name.split(".")[-1]):
                BaseModel.deserialize(record)
        record = model.serialize()
        del record["descriptor"]["config"]["moe"]
        with pytest.raises(ValueError, match="Unexpected expert parameter"):
            BaseModel.deserialize(record)

    @pytest.mark.parametrize("variant", ["listed", "element", "descriptor", "fitting"])
    def test_merge_keeping_the_elements_is_exact(self, variant: str) -> None:
        model = build_model(variant, jitter=True, vacuum_ref=True)
        randomize_experts(model, 6)
        merged = merged_copy(model, elements=ALL_ELEMENTS)
        for component in components(merged):
            assert not component.has_expert_router()
            assert all(not value.any() for value in component.branch_local_parameters())
        torch.testing.assert_close(
            energy(merged, key="atom_energy"),
            energy(model, key="atom_energy"),
            rtol=1e-12,
            atol=1e-12,
        )

    @pytest.mark.parametrize("variant", sorted(VARIANTS))
    def test_plain_merge_is_the_model_without_element_weights(
        self, variant: str
    ) -> None:
        model = build_model(variant, jitter=True, vacuum_ref=True)
        randomize_experts(model, 8)
        merged = merged_copy(model)
        # The merged model has the structure of the model without `moe`.
        assert not any(part.has_experts() for part in components(merged))
        record = merged.serialize()
        plain = build_model(vacuum_ref=True).serialize()
        assert record["descriptor"]["config"]["moe"] is None
        for name in ("descriptor", "fitting"):
            assert record[name].keys() == plain[name].keys()
            assert record[name]["@variables"].keys() == plain[name]["@variables"].keys()
        # Frames without element-specific weights have the merged atomic energies.
        expected = mat_energy(model, key="atom_energy")
        for candidate in (merged, BaseModel.deserialize(record).cpu().eval()):
            torch.testing.assert_close(
                energy(candidate, key="atom_energy"), expected, rtol=1e-12, atol=1e-12
            )

    @pytest.mark.parametrize("variant", ["full", "listed", "task", "element"])
    def test_reference_removes_the_moe_weights_of_isolated_atoms(
        self, variant: str
    ) -> None:
        # One atom per frame, in the ground state its reference is taken in.
        atype = np.arange(len(TYPE_MAP)).reshape(-1, 1)
        coord = np.zeros((len(TYPE_MAP), 1, 3))
        box = np.tile((np.eye(3) * 40.0).reshape(1, 9), (len(TYPE_MAP), 1))

        model = build_model(variant, jitter=True, vacuum_ref=True)
        state = np.asarray(model.atomic_model.vacuum_conditions()["charge_spin"])

        def isolated(model: BaseModel, evaluate: Callable = energy) -> torch.Tensor:
            return evaluate(model, coord, atype, box, charge_spin=state)

        expected = isolated(model)
        randomize_experts(model, 10)
        merged = merged_copy(model, elements=() if variant == "task" else ALL_ELEMENTS)
        for actual in (isolated(model), isolated(model, mat_energy), isolated(merged)):
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        graph, types, _ = local_graph(
            model.atomic_model,
            torch.from_numpy(coord),
            torch.from_numpy(atype),
            torch.from_numpy(box),
            bounded_neighbors=False,
        )
        masked = model.atomic_model.forward_common_atomic_graph(
            graph, types, node_mask=torch.zeros_like(types, dtype=torch.bool)
        )
        assert not masked["energy"].any()
        # Without the reference the MoE weights move these energies.
        plain = build_model(variant, jitter=True)
        unreferenced = isolated(plain)
        randomize_experts(plain, 10)
        assert torch.abs(isolated(plain) - unreferenced).min() > 1e-6

    def test_charge_indices_checked_before_conversion(self) -> None:
        """An invalid condition cannot alias a valid row of either embedding."""
        model = build_model("full")
        for pair in ([-101, 1], [0, -1], [0.5, 1], [0, 1.5]):
            with pytest.raises(ValueError, match=r"charge|multiplicity"):
                energy(model, charge_spin=np.array([[0, 1], pair]))

    @pytest.mark.parametrize("variant", ["full", "router"])
    def test_merged_charge_spin_is_the_default_input(self, variant: str) -> None:
        model = build_model(variant, jitter=True)
        randomize_experts(model, 9)
        merged = merged_copy(model, charge_spin=[1.0, 2.0])
        assert merged.atomic_model.descriptor.get_default_chg_spin() == [1.0, 2.0]
        state = np.array([[1.0, 2.0]] * 2)
        reference = mat_energy(model, charge_spin=state)
        for kwargs in ({}, {"charge_spin": state}):
            torch.testing.assert_close(
                energy(merged, **kwargs), reference, rtol=1e-12, atol=1e-12
            )

    @pytest.mark.parametrize(
        ("variant", "options", "message"),
        [
            ("router", {"elements": ALL_ELEMENTS}, "no weights of elements"),
            ("fitting", {"charge_spin": [1.0, 2.0]}, "No descriptor router"),
            ("task", {"charge_spin": [1.0, 2.0]}, "No descriptor router"),
        ],
    )
    def test_invalid_merge_scenarios(
        self, variant: str, options: dict, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            merged_copy(build_model(variant), **options)


def mat_energy(
    model: BaseModel,
    coord: np.ndarray = COORD,
    atype: np.ndarray = ATYPE,
    box: np.ndarray = BOX,
    *,
    draws: list[float] | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run merge-aware training with one fixed draw per frame."""
    samples = np.zeros(len(coord)) if draws is None else np.asarray(draws)
    assert samples.shape == (len(coord),)
    calls = []

    def draw(
        reference: torch.Tensor, nframes: int, *, rng: np.random.Generator | None
    ) -> torch.Tensor:
        assert rng is None
        calls.append(nframes)
        assert nframes == len(coord)
        return reference.new_tensor(samples)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(computation, "xp_uniform", draw)
        for module in model.modules():
            patch.setattr(module, "training", True)
        for component in components(model):
            if component.moe is not None:
                patch.setitem(component.moe, "mat_prob", 0.5)
        result = energy(model, coord, atype, box, **kwargs)
    assert calls == [len(coord)]
    return result


class TestConditions:
    @torch.no_grad()
    def test_charge_spin_and_task_move_the_router(self) -> None:
        model = build_model("full", jitter=True)
        randomize_experts(model, 3)
        descriptor = model.atomic_model.descriptor
        router = descriptor.expert_router
        slots = torch.arange(1 + descriptor.n_elements)
        states = descriptor.charge_spin_embedding(
            torch.tensor([[0.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
        )

        def coefficients(frame: int) -> torch.Tensor:
            return router(
                descriptor.adam_task_embedding,
                torch.full_like(slots, frame),
                slots,
                states,
            )

        reference = coefficients(0)
        torch.testing.assert_close(
            reference.sum(dim=-1),
            torch.ones_like(reference[..., 0]),
            rtol=1e-12,
            atol=1e-12,
        )
        # The coefficients follow the state of the frame, the element and the task.
        assert torch.abs(coefficients(1) - reference).max() > 1e-6
        assert torch.abs(reference[1:] - reference[:1]).max() > 1e-6
        descriptor.adam_task_embedding.normal_(
            generator=torch.Generator().manual_seed(3)
        )
        assert torch.abs(coefficients(0) - reference).max() > 1e-6

    @pytest.mark.parametrize("variant", ["full", "element"])
    def test_frames_of_a_batch_take_their_own_conditions(self, variant: str) -> None:
        model = build_model(variant, jitter=True, vacuum_ref=True)
        randomize_experts(model, 12)
        state = np.array([[0.0, 1.0], [1.0, 2.0]])
        draws = [0.1, 0.9]
        batch = mat_energy(model, draws=draws, charge_spin=state)
        for frame in range(2):
            single = mat_energy(
                model,
                COORD[frame : frame + 1],
                ATYPE[frame : frame + 1],
                BOX[frame : frame + 1],
                draws=draws[frame : frame + 1],
                charge_spin=state[frame : frame + 1],
            )
            torch.testing.assert_close(batch[frame], single[0], rtol=1e-12, atol=1e-12)
        # The first frame runs without its element weights, the second with them.
        dropped = mat_energy(model, charge_spin=state)
        kept = energy(model, charge_spin=state)
        torch.testing.assert_close(batch[0], dropped[0], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(batch[1], kept[1], rtol=1e-12, atol=1e-12)
        assert torch.abs(dropped - kept).min() > 1e-6

    def test_kept_elements_compute_the_model_on_their_atoms(self) -> None:
        model = build_model("full", jitter=True)
        randomize_experts(model, 5)
        merged = merged_copy(model, elements=("H", "O"))
        for component in components(merged):
            assert component.moe["element"] == ["H", "O"]
            assert component.moe["n_experts"] == 0
        atype = np.array([[0, 2, 2, 0, 0, 0], [2, 2, 0, 0, 2, 2]])
        torch.testing.assert_close(
            energy(merged, atype=atype),
            energy(model, atype=atype),
            rtol=1e-12,
            atol=1e-12,
        )
        # Carbon uses the weights shared by the elements.
        assert torch.abs(energy(merged) - energy(model)).max() > 1e-6
        torch.testing.assert_close(
            energy(merged_copy(merged)),
            energy(merged_copy(model)),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_merged_model_folds_its_vacuum_reference(self) -> None:
        model = build_model("full", jitter=True, vacuum_ref=True)
        randomize_experts(model, 4)
        merged = merged_copy(model, elements=("H", "O"))
        atype = np.array([[0, 2, 2, 0, 0, 0], [2, 2, 0, 0, 2, 2]])
        reference = energy(merged, atype=atype)
        torch.testing.assert_close(
            reference, energy(model, atype=atype), rtol=1e-12, atol=1e-12
        )
        # Without a router the reference of an atom depends on its type alone.
        merged.atomic_model.fold_vacuum_reference()
        assert not merged.atomic_model.fitting_net.needs_vacuum_descriptor()
        torch.testing.assert_close(
            energy(merged, atype=atype), reference, rtol=1e-12, atol=1e-12
        )

    def test_merge_refuses_what_it_cannot_keep_or_drop(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The descriptor of this model has weights for H and O, the fitting for C.
        model = build_model("listed", jitter=True)
        randomize_experts(model, 2)
        reference = energy(model)
        for elements in (("C",), ("H",)):
            with pytest.raises(ValueError, match="no weights of their own"):
                merge_experts(model, ExpertScenario(elements=elements))
        task_only = build_model("task")
        with pytest.raises(ValueError, match="no weights of elements"):
            merge_experts(task_only, ExpertScenario(elements=ALL_ELEMENTS))
        # A refused merge leaves the model as it was.
        for refused in (model, task_only):
            assert all(component.has_experts() for component in components(refused))
        assert model.atomic_model.has_expert_router()
        assert torch.equal(energy(model), reference)

        untrained = build_model(descriptor={"moe": {"n_experts": 0, "mat_prob": 0.0}})
        with pytest.raises(ValueError, match="mat_prob"):
            merged_copy(untrained)
        # Keeping a part of the elements serves systems of these elements.
        with caplog.at_level("WARNING"):
            merged_copy(untrained, elements=("H",))
        assert "weights only for ['H']" in caplog.text
        caplog.clear()
        with caplog.at_level("WARNING"):
            merged_copy(untrained, elements=ALL_ELEMENTS)
        assert not caplog.text
        with pytest.raises(ValueError, match="no MoE"):
            merged_copy(build_model())

    def test_element_slots_are_matched_by_name(self) -> None:
        model = build_model("element")
        task = build_model("task")
        listed = build_model("listed")
        assert [part.slot_elements() for part in components(model)] == [
            TYPE_MAP,
            TYPE_MAP,
        ]
        assert [part.slot_elements() for part in components(task)] == [None, None]
        assert [part.slot_elements() for part in components(listed)] == [
            ["H", "O"],
            ["C"],
        ]
        for target, source in (
            (model, build_model("full")),
            (model, task),
            (listed, merged_copy(listed, elements=ALL_ELEMENTS)),
        ):
            for name in ("descriptor", "fitting_net"):
                check_slot_elements(
                    getattr(target.atomic_model, name),
                    getattr(source.atomic_model, name),
                    name,
                )
        with pytest.raises(ValueError, match=r"descriptor: .*belong to \['H', 'O'\]"):
            check_slot_elements(
                model.atomic_model.descriptor,
                listed.atomic_model.descriptor,
                "descriptor",
            )
        reordered = build_model(
            descriptor={"moe": {"n_experts": 0, "element": ["O", "H"]}}
        )
        with pytest.raises(ValueError, match="in this order"):
            check_slot_elements(
                reordered.atomic_model.descriptor,
                listed.atomic_model.descriptor,
                "descriptor",
            )

    def test_router_without_conditions_is_refused_off_the_graph(self) -> None:
        descriptor = build_model("full").atomic_model.descriptor
        with pytest.raises(
            ValueError, match="ExpertCondition with node_frame and charge_spin"
        ):
            descriptor._expert_route(torch.zeros(4, dtype=torch.int64), None)

    def test_type_map_change_keeps_the_element_weights(self) -> None:
        model = build_model("fitting", jitter=True)
        randomize_experts(model, 4)
        fitting = model.atomic_model.fitting_net
        changed = copy.deepcopy(fitting)
        changed.change_type_map(["O", "N", "H", "C"])
        assert changed.moe["element"] == TYPE_MAP
        assert changed.element_slot == [3, 0, 1, 2]
        rng = np.random.default_rng(1)
        descriptor = torch.from_numpy(rng.normal(size=(1, 3, fitting.dim_descrpt)))
        torch.testing.assert_close(
            changed(descriptor, torch.tensor([[2, 3, 0]]))["energy"],
            fitting(descriptor, torch.tensor([[0, 1, 2]]))["energy"],
            rtol=1e-12,
            atol=1e-12,
        )


def test_plain_record_omits_expert_configuration() -> None:
    """A plain DPA4 record restores a model without experts."""
    model = expand_model_preset({"preset": "dpa4-nano-v20260911", "type_map": TYPE_MAP})
    model["descriptor"].update(sel=40, seed=1)
    data = normalize_model(model)
    data["type"] = "standard"
    record = build(data).atomic_model.serialize()
    assert "moe" not in record["fitting"]
    assert not DPAtomicModel.deserialize(record).has_experts()


def test_native_spin_merge_keeps_the_moment_input() -> None:
    config = native_spin_config()
    config["descriptor"].update(
        add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0], moe={"n_experts": 3}
    )
    del config["fitting_net"]["seed"]
    config["fitting_net"]["moe"] = {"n_experts": 2}
    # A fresh model starts spin-free; jittering its zero arrays (spin maps and
    # MoE weights among them) makes the moments and the experts matter.
    model = (
        BaseModel.deserialize(
            jitter_zero_arrays(build(config).serialize(), np.random.default_rng(9))
        )
        .cpu()
        .eval()
    )
    rng = np.random.default_rng(5)
    coord = torch.from_numpy(rng.uniform(0.5, 5.5, size=(1, 6, 3)))
    atype = torch.tensor([[0, 0, 1, 0, 1, 1]])
    box = 8.0 * torch.eye(3, dtype=torch.float64)[None]
    spin = torch.from_numpy(rng.normal(size=(1, 6, 3)))
    state = coord.new_tensor([[0.0, 3.0]])
    set_expert_state(model, torch.zeros_like)
    plain = forward_graph(model, coord, atype, spin=spin, box=box, charge_spin=state)
    randomize_experts(model, seed=19)
    active = forward_graph(model, coord, atype, spin=spin, box=box, charge_spin=state)
    assert (active["energy"] - plain["energy"]).abs().max() > 1e-8
    merged = merged_copy(model, charge_spin=[0.0, 3.0], elements=ALL_ELEMENTS)
    assert merged.has_spin() and merged.get_type_map() == ["Ni", "O"]
    energies = []
    for moments in (spin, 2.0 * spin):
        expected = forward_graph(
            model, coord, atype, spin=moments, box=box, charge_spin=state
        )
        actual = forward_graph(merged, coord, atype, spin=moments, box=box)
        torch.testing.assert_close(
            actual["atom_energy"], expected["atom_energy"], rtol=1e-12, atol=1e-12
        )
        energies.append(actual["energy"])
    assert (energies[1] - energies[0]).abs().max() > 1e-8


def test_merge_preserves_shared_components_across_terms() -> None:
    """Repeated leaves share a merge, while equal independent leaves stay distinct."""
    moe = {"n_experts": 2}
    second = expert_model_config(moe)["descriptor"]
    params = hybrid_expert_params(moe, moe, extra_descriptors=[second])
    term = activate_experts(build(params), seed=11).atomic_model
    leaf = term.descriptor.descrpt_list[0]
    term.descriptor = DescrptHybrid(list=[leaf, leaf])
    other = copy.deepcopy(term)
    independent = other.descriptor.descrpt_list[0]
    other.descriptor = DescrptHybrid(list=[leaf, independent])
    other.fitting_net = term.fitting_net
    model = (
        LinearEnergyModel(models=[term, other], type_map=TYPE_MAP, weights="mean")
        .to(default_device())
        .eval()
    )
    batch = expert_inputs()
    expected = forward_graph(model, *batch)
    merge_experts(model, ExpertScenario(elements=ALL_ELEMENTS))
    first, repeated = term.descriptor.descrpt_list
    assert first is repeated is other.descriptor.descrpt_list[0]
    assert first is not other.descriptor.descrpt_list[1]
    assert term.fitting_net is other.fitting_net
    assert not any(module.training for module in model.modules())
    assert_same_output(forward_graph(model, *batch), expected)


def test_hybrid_expert_slots() -> None:
    """Each leaf follows its own slot order through merging and fine-tuning."""
    batch = expert_inputs()
    second_leaf = expert_model_config(
        {"n_experts": 0, "element": ["O", "H"]}, vacuum_ref=True
    )["descriptor"]
    second_leaf["seed"] = 2
    two_params = hybrid_expert_params(
        {"n_experts": 2, "element": ["H", "O"]}, extra_descriptors=[second_leaf]
    )
    two_model = activate_experts(
        build(copy.deepcopy(two_params)).to(default_device()).eval(), seed=11
    )
    banks = element_banks(two_model)
    assert len(banks) == 6
    leaves = two_model.atomic_model.descriptor.descrpt_list
    for index, slots in enumerate(([1, 0, 2], [2, 0, 1])):
        leaf = leaves[index]
        node, edge, experts = (bank for bank in banks if bank.leaf == index)
        (node_table,) = node.parameters
        (edge_table,) = edge.parameters
        assert node_table is leaf.type_embedding.adam_type_embedding
        assert edge_table is leaf.env_seed_embedding.env_type_embed.adam_type_embedding
        assert node.slots == edge.slots == [1, 2, 3]
        assert node.mat_prob == edge.mat_prob == 0.0
        assert set(experts.parameters) == set(leaf.element_banks()[0])
        assert experts.slots == slots
        assert experts.mat_prob == leaf.moe["mat_prob"]
    with pytest.raises(ValueError, match="different element slot"):
        two_model.atomic_model.descriptor.element_banks()

    fixed_cs = torch.tensor([[1.0, 2.0]] * 2, device=default_device())
    record = jitter_zero_arrays(two_model.serialize(), np.random.default_rng(11))
    original = BaseModel.deserialize(record).to(default_device()).eval()
    expected = forward_graph(original, *batch, charge_spin=fixed_cs)
    merged_two = copy.deepcopy(original)
    merge_experts(
        merged_two, ExpertScenario(charge_spin=[1.0, 2.0], elements=ALL_ELEMENTS)
    )
    assert not any(module.training for module in merged_two.modules())
    assert merged_two.get_default_chg_spin() == [1.0, 2.0]
    np.testing.assert_array_equal(
        merged_two.atomic_model.preset_out_bias["@charge_spin"],
        original.atomic_model.preset_out_bias["@charge_spin"],
    )
    assert_same_output(forward_graph(merged_two, *batch), expected)
    assert_same_output(
        forward_graph(merged_two, *batch, charge_spin=fixed_cs), expected
    )

    swapped_leaf = copy.deepcopy(second_leaf)
    swapped_leaf["moe"] = {"n_experts": 0, "element": ["H", "O"]}
    swapped_model = build(
        hybrid_expert_params(
            {"n_experts": 2, "element": ["H", "O"]}, extra_descriptors=[swapped_leaf]
        )
    ).to(default_device())
    aligned_finetune_state(
        two_model,
        build(copy.deepcopy(two_params)).to(default_device()),
        fresh_fitting={"atomic_model."},
    )
    with pytest.raises(ValueError, match=r"descrpt_list\.1:.*in this order"):
        aligned_finetune_state(
            two_model, swapped_model, fresh_fitting={"atomic_model."}
        )
