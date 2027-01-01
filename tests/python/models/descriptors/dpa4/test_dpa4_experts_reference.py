# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixture of experts (MoE) of the dpmodel DPA4 descriptor and of the fitting networks."""

import copy
import json
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import pytest

import deepmd.dpmodel.atomic_model.dp_atomic_model as atomic_module
from deepmd.config.factory import (
    get_model,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.geometry import (
    build_batch_graph,
)
from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
from deepmd.dpmodel.model.expert_merge import (
    check_slot_elements,
    merge_experts,
)
from deepmd.dpmodel.nn.expert_route import (
    ALL_ELEMENTS,
    ExpertScenario,
)
from deepmd.dpmodel.serialization import (
    array_to_record,
    record_to_array,
    traverse_model_dict,
)

from .....cases.models.dpa4 import (
    expert_geometry,
    expert_model_config,
    jitter_zero_arrays,
    native_spin_config,
)
from .....cases.training.config import (
    normalize_model,
)
from ....support.expert_weights import (
    set_component_state,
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


def components(model):
    atomic_model = model.atomic_model
    return atomic_model.descriptor, atomic_model.fitting_net


def set_expert_state(model, draw):
    """Replace every expert array and task increment of the model by ``draw(array)``."""
    for component in components(model):
        set_component_state(component, draw)


def randomize_experts(model, seed):
    """Give every expert array and task increment a small random value."""
    rng = np.random.default_rng(seed)
    set_expert_state(model, lambda value: rng.normal(0.0, 0.05, value.shape))


def build_model(variant=None, *, jitter=False, descriptor=None, **fitting):
    descriptor_moe, fitting_moe = VARIANTS[variant] if variant else (None, None)
    model = expert_model_config(
        descriptor_moe, fitting_moe, vacuum_ref=fitting.get("vacuum_ref", False)
    )
    model["descriptor"].update(descriptor or {})
    model["fitting_net"].update(fitting)
    data = normalize_model(model)
    data["type"] = "standard"
    model = get_model(data)
    assert model.atomic_model.fitting_net.needs_vacuum_descriptor() == bool(
        fitting.get("vacuum_ref")
    )
    if not jitter:
        return model
    # A fresh DPA4 zero-initializes its residual output projections, so its
    # energy would not depend on the geometry at all. Jittering them makes the
    # messages, and with them the expert maps, reach the energy; the expert
    # weights keep the zero start of a fresh model.
    model = BaseModelDP.deserialize(
        jitter_zero_arrays(model.serialize(), np.random.default_rng(7))
    )
    set_expert_state(model, np.zeros_like)
    return model


def energy(model, coord=COORD, atype=ATYPE, box=BOX, key="energy_redu", **kwargs):
    nf = coord.shape[0]
    out = model.call_common(
        coord.reshape(nf, -1), atype, box, neighbor_graph_method="dense", **kwargs
    )
    return out[key]


def merged_copy(model, **scenario):
    merged = copy.deepcopy(model)
    merge_experts(merged, ExpertScenario(**scenario))
    return merged


class TestExpertModel:
    @pytest.mark.parametrize("variant", ["full", "descriptor", "fitting", "task"])
    def test_initial_model_equals_the_plain_model(self, variant: str) -> None:
        # The expert increments vanish at initialization. Its batched matrix
        # products can round differently from the plain dense products.
        np.testing.assert_array_max_ulp(
            energy(build_model(variant)), energy(build_model()), maxulp=2
        )

    @pytest.mark.parametrize("variant", ["full", "listed", "descriptor", "fitting"])
    def test_symmetries_and_serialization(self, variant: str) -> None:
        model = build_model(variant, jitter=True)
        randomize_experts(model, 2)
        reference = energy(model)
        assert np.abs(reference - energy(build_model(jitter=True))).max() > 1e-3
        # The symmetry checks below are only meaningful while the energy
        # responds to the geometry.
        assert np.abs(energy(model, 1.3 * COORD) - reference).max() > 1e-6
        rotation, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
        rotated = energy(
            model,
            COORD @ rotation.T,
            ATYPE,
            (BOX.reshape(2, 3, 3) @ rotation.T).reshape(2, 9),
        )
        np.testing.assert_allclose(rotated, reference, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            energy(model, -COORD), reference, rtol=1e-10, atol=1e-10
        )
        order = np.random.default_rng(5).permutation(6)
        np.testing.assert_allclose(
            energy(model, COORD[:, order], ATYPE[:, order]),
            reference,
            rtol=1e-10,
            atol=1e-10,
        )
        restored = BaseModelDP.deserialize(model.serialize())
        np.testing.assert_array_equal(energy(restored), reference)
        # The record survives the JSON form of an exported model.
        record = json.loads(
            json.dumps(traverse_model_dict(model.serialize(), array_to_record))
        )
        restored = BaseModelDP.deserialize(traverse_model_dict(record, record_to_array))
        np.testing.assert_array_equal(energy(restored), reference)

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
                BaseModelDP.deserialize(record)
        record = model.serialize()
        del record["descriptor"]["config"]["moe"]
        with pytest.raises(ValueError, match="Unexpected expert parameter"):
            BaseModelDP.deserialize(record)

    @pytest.mark.parametrize("variant", ["listed", "element", "descriptor", "fitting"])
    def test_merge_keeping_the_elements_is_exact(self, variant: str) -> None:
        model = build_model(variant, jitter=True, vacuum_ref=True)
        randomize_experts(model, 6)
        merged = merged_copy(model, elements=ALL_ELEMENTS)
        for component in components(merged):
            assert not component.has_expert_router()
            assert all(
                not np.any(value) for value in component.branch_local_parameters()
            )
        np.testing.assert_allclose(
            energy(merged, key="energy"),
            energy(model, key="energy"),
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
        expected = mat_energy(model, key="energy")
        for candidate in (merged, BaseModelDP.deserialize(record)):
            np.testing.assert_allclose(
                energy(candidate, key="energy"), expected, rtol=1e-12, atol=1e-12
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

        def isolated(model: BaseModelDP, evaluate: Callable = energy) -> np.ndarray:
            return evaluate(model, coord, atype, box, charge_spin=state)

        expected = isolated(model)
        randomize_experts(model, 10)
        merged = merged_copy(model, elements=() if variant == "task" else ALL_ELEMENTS)
        for actual in (isolated(model), isolated(model, mat_energy), isolated(merged)):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        graph, types, _ = build_batch_graph(
            model.atomic_model, coord, atype, box, bounded_neighbors=False
        )
        masked = model.atomic_model.forward_common_atomic_graph(
            graph, types, node_mask=np.zeros_like(types, dtype=bool)
        )
        np.testing.assert_array_equal(masked["energy"], 0.0)
        # Without the reference the MoE weights move these energies.
        plain = build_model(variant, jitter=True)
        unreferenced = isolated(plain)
        randomize_experts(plain, 10)
        assert np.abs(isolated(plain) - unreferenced).min() > 1e-6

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
            np.testing.assert_allclose(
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
    model: BaseModelDP,
    coord: np.ndarray = COORD,
    atype: np.ndarray = ATYPE,
    box: np.ndarray = BOX,
    *,
    draws: list[float] | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Run merge-aware training with one fixed draw per frame."""
    samples = np.zeros(len(coord)) if draws is None else np.asarray(draws)
    assert samples.shape == (len(coord),)
    calls = []

    def draw(reference: np.ndarray, nframes: int) -> np.ndarray:
        calls.append(nframes)
        assert nframes == len(coord)
        return samples.astype(reference.dtype)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atomic_module, "xp_uniform", draw)
        patch.setattr(model.atomic_model, "training", True, raising=False)
        for component in components(model):
            if component.moe is not None:
                patch.setitem(component.moe, "mat_prob", 0.5)
        result = energy(model, coord, atype, box, **kwargs)
    assert calls
    return result


class TestConditions:
    def test_charge_spin_and_task_move_the_router(self) -> None:
        model = build_model("full", jitter=True)
        randomize_experts(model, 3)
        descriptor = model.atomic_model.descriptor
        router = descriptor.expert_router
        slots = np.arange(1 + descriptor.n_elements)
        states = descriptor.charge_spin_embedding(np.array([[0.0, 1.0], [1.0, 2.0]]))

        def coefficients(frame):
            return router(
                descriptor.adam_task_embedding,
                np.full_like(slots, frame),
                slots,
                states,
            )

        reference = coefficients(0)
        np.testing.assert_allclose(reference.sum(axis=-1), 1.0, rtol=1e-12, atol=1e-12)
        # The coefficients follow the state of the frame, the element and the task.
        assert np.abs(coefficients(1) - reference).max() > 1e-6
        assert np.abs(reference[1:] - reference[:1]).max() > 1e-6
        descriptor.adam_task_embedding = np.random.default_rng(3).normal(
            0.0, 1.0, descriptor.adam_task_embedding.shape
        )
        assert np.abs(coefficients(0) - reference).max() > 1e-6

    @pytest.mark.parametrize("variant", ["full", "element"])
    def test_frames_of_a_batch_take_their_own_conditions(self, variant) -> None:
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
            np.testing.assert_allclose(batch[frame], single[0], rtol=1e-12, atol=1e-12)
        # The first frame runs without its element weights, the second with them.
        dropped = mat_energy(model, charge_spin=state)
        kept = energy(model, charge_spin=state)
        np.testing.assert_allclose(batch[0], dropped[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(batch[1], kept[1], rtol=1e-12, atol=1e-12)
        assert np.abs(dropped - kept).min() > 1e-6

    def test_kept_elements_compute_the_model_on_their_atoms(self) -> None:
        model = build_model("full", jitter=True)
        randomize_experts(model, 5)
        merged = merged_copy(model, elements=("H", "O"))
        for component in components(merged):
            assert component.moe["element"] == ["H", "O"]
            assert component.moe["n_experts"] == 0
        atype = np.array([[0, 2, 2, 0, 0, 0], [2, 2, 0, 0, 2, 2]])
        np.testing.assert_allclose(
            energy(merged, atype=atype),
            energy(model, atype=atype),
            rtol=1e-12,
            atol=1e-12,
        )
        # Carbon uses the weights shared by the elements.
        assert np.abs(energy(merged) - energy(model)).max() > 1e-6
        np.testing.assert_allclose(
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
        np.testing.assert_allclose(
            reference, energy(model, atype=atype), rtol=1e-12, atol=1e-12
        )
        # Without a router the reference of an atom depends on its type alone.
        merged.atomic_model.fold_vacuum_reference()
        assert not merged.atomic_model.fitting_net.needs_vacuum_descriptor()
        np.testing.assert_allclose(
            energy(merged, atype=atype), reference, rtol=1e-12, atol=1e-12
        )

    def test_merge_refuses_what_it_cannot_keep_or_drop(self, caplog) -> None:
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
        np.testing.assert_array_equal(energy(model), reference)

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
            descriptor._expert_route(np.zeros(4, dtype=np.int64), None)

    def test_type_map_change_keeps_the_element_weights(self) -> None:
        model = build_model("fitting", jitter=True)
        randomize_experts(model, 4)
        fitting = model.atomic_model.fitting_net
        changed = copy.deepcopy(fitting)
        changed.change_type_map(["O", "N", "H", "C"])
        assert changed.moe["element"] == TYPE_MAP
        assert changed.element_slot == [3, 0, 1, 2]
        rng = np.random.default_rng(1)
        descriptor = rng.normal(size=(1, 3, fitting.dim_descrpt))
        np.testing.assert_allclose(
            changed.call(descriptor, np.array([[2, 3, 0]]))["energy"],
            fitting.call(descriptor, np.array([[0, 1, 2]]))["energy"],
            rtol=1e-12,
            atol=1e-12,
        )


def test_plain_record_omits_expert_configuration() -> None:
    """A plain DPA4 record restores a model without experts."""
    model = expand_model_preset({"preset": "dpa4-nano-v20260911", "type_map": TYPE_MAP})
    model["descriptor"].update(sel=40, seed=1)
    data = normalize_model(model)
    data["type"] = "standard"
    record = get_model(data).atomic_model.serialize()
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
    model = BaseModelDP.deserialize(
        jitter_zero_arrays(get_model(config).serialize(), np.random.default_rng(9))
    )
    merged = merged_copy(model, charge_spin=[0.0, 3.0], elements=ALL_ELEMENTS)
    assert merged.has_spin() and merged.get_type_map() == ["Ni", "O"]
    rng = np.random.default_rng(5)
    coord = rng.uniform(0.5, 5.5, size=(1, 6, 3))
    atype = np.array([[0, 0, 1, 0, 1, 1]])
    box = 8.0 * np.eye(3)[None]
    spin = rng.normal(size=(1, 6, 3))
    state = np.array([[0.0, 3.0]])
    expected = model.call(coord, atype, spin, box=box, charge_spin=state)
    actual = merged.call(coord, atype, spin, box=box)
    np.testing.assert_allclose(
        actual["atom_energy"], expected["atom_energy"], rtol=1e-12, atol=1e-12
    )
    flipped = merged.call(coord, atype, 2.0 * spin, box=box)
    assert np.abs(flipped["energy"] - actual["energy"]).max() > 1e-8


def test_sharing_keeps_the_task_and_merges_the_envelope_mass() -> None:
    base, replica = (
        build_model("full", descriptor={"density_floor": 0.5}).atomic_model.descriptor
        for _ in range(2)
    )
    base.envelope_mass[...] = 2.0
    base.envelope_count = 100.0
    replica.envelope_mass[...] = 5.0
    replica.envelope_count = 50.0
    replica.share_params(base, 0, model_prob=2.0)
    # (100 * 2 + 2 * 50 * 5) / (100 + 2 * 50)
    np.testing.assert_allclose(replica.envelope_mass, 3.5)
    assert replica.envelope_mass is base.envelope_mass
    null_mass = base.blocks[0].so2_conv.adamw_attn_z_bias_raw
    assert null_mass is not None
    np.testing.assert_allclose(np.log1p(np.exp(null_mass)), 0.5 * 3.5, rtol=1e-6)
    # The networks and the router are shared; the task is the replica's own.
    assert replica.blocks is base.blocks
    assert replica.expert_router is base.expert_router
    assert replica.task_weight[0] is not base.task_weight[0]
    assert replica.adam_task_embedding is not base.adam_task_embedding
    # On restart, reuse the base mass without counting the replica twice.
    resumed = build_model(
        "full", descriptor={"density_floor": 0.5}
    ).atomic_model.descriptor
    resumed.envelope_mass[...] = 9.0
    resumed.envelope_count = 50.0
    resumed.share_params(base, 0, model_prob=2.0, resume=True)
    assert resumed.envelope_mass is base.envelope_mass
    np.testing.assert_allclose(base.envelope_mass, 3.5)
    assert base.envelope_count == 200.0
