# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind observations from a selected data task to independent predictions."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.atomistic.quantities import (
    DENSITY,
    GRID,
    POPULATION,
    QuantitySpec,
)
from deepmd.data.reading.columns import (
    column_names,
)
from deepmd.data.reading.fields import (
    ATOMIC_WEIGHT,
    FORCE_WEIGHT,
    energy_auxiliaries,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    ENERGY_COLUMNS,
    ENERGY_OUTPUTS,
    MAGNETIC_COLUMNS,
    MAGNETIC_OUTPUTS,
    TENSOR_READOUTS,
    readout_columns,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.infer.prediction.session import (
        Session,
    )


def _selected_model(model: dict[str, Any], task: str | None) -> dict[str, Any]:
    """Apply parent and shared defaults only to the requested branch."""
    from deepmd.dpmodel.assembly.sharing import (
        shared_references,
        task_models,
    )
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    if task is None:
        return expand_model_preset(model)
    expanded = expand_model_preset(
        {**model, "model_dict": {task: model["model_dict"][task]}}
    )
    branches = task_models(expanded)
    shared = expanded.get("shared_dict", {})
    for name, uses in shared_references(branches).items():
        for use in uses:
            if use.field not in ("type_map", "fitting_net", "descriptor", "spin"):
                continue
            if name not in shared:
                raise ValueError(
                    f"Task {task!r} refers to missing shared entry {name!r}"
                )
            use.assign(branches, shared[name])
    return branches[task]


def _conditions(branch: dict[str, Any], spin: bool) -> dict[str, QuantitySpec]:
    """Resolve a shared input once, including learned terms in a composition."""
    from deepmd.dpmodel.conditions.inputs import (
        condition_specs,
        shared_condition_width,
    )
    from deepmd.dpmodel.definition.constraints import (
        descriptor_leaves,
    )

    terms = branch["models"] if branch.get("type") == "linear_ener" else [branch]

    def width(name: str) -> int:
        return shared_condition_width(
            name,
            (
                (f"models[{i}]", term.get("fitting_net", {}).get(f"numb_{name}", 0))
                for i, term in enumerate(terms)
            ),
        )

    charge = any(
        leaf.get("add_chg_spin_ebd")
        for term in terms
        for leaf in descriptor_leaves(term.get("descriptor", {}))
    )
    return condition_specs(
        width("fparam"), width("aparam"), charge_spin=charge, spin=spin
    )


def _labels(kind: str, fitting: dict[str, Any], spin: bool) -> dict[str, QuantitySpec]:
    """Declare the complete label set before choosing any comparison subset."""
    if kind == "ener":
        columns = MAGNETIC_COLUMNS if spin else ENERGY_COLUMNS
        specs = MAGNETIC_OUTPUTS if spin else ENERGY_OUTPUTS
        return {key: specs[name] for name, key in columns.items()}
    if kind == "population":
        return {"atom_population": POPULATION}
    if kind == "density":
        return {"density": DENSITY}
    if kind == "property":
        name, shape = fitting["property_name"], [fitting["task_dim"]]
    elif kind == "dos":
        name, shape = "dos", [fitting["numb_dos"]]
    elif kind in TENSOR_READOUTS:
        name, shape = TENSOR_READOUTS[kind]
    else:
        return {}
    references, specs = readout_columns(kind, name, shape)
    return {key: specs[name] for name, key in references.items()}


def _auxiliary_columns(kind: str, loss: dict[str, Any]) -> dict[str, QuantitySpec]:
    """Reserve only the auxiliary fields used by the selected supervision."""
    if kind == "ener":
        # Full validation still uses the declared energy coefficients when
        # the training schedule gives energy residuals zero weight.
        fields = energy_auxiliaries(
            weighted_force=bool(loss.get("start_pref_pf") or loss.get("limit_pref_pf")),
            default_weight=loss.get("use_default_pf", False),
            generalized=loss.get("numb_generalized_coord", 0)
            if loss.get("start_pref_gf") or loss.get("limit_pref_gf")
            else 0,
            weighted_energy=loss.get("enable_atom_ener_coeff", False),
        )
        return {field.key: field.source_quantity for field in fields}
    if (
        kind in TENSOR_READOUTS
        and loss.get("pref_atomic")
        and loss.get("enable_atomic_weight")
    ):
        return {ATOMIC_WEIGHT.key: ATOMIC_WEIGHT.source_quantity}
    return {}


@dataclass(frozen=True)
class DataTask:
    """Storage and physical conventions owned by a training input."""

    source: str
    kind: str | None
    labels: dict[str, QuantitySpec]
    conditions: dict[str, QuantitySpec]
    type_map: tuple[str, ...] | None
    selected: frozenset[str] | None
    intensive: bool | None

    @classmethod
    def from_config(
        cls, config: dict[str, Any], task: str | None, source: str
    ) -> DataTask:
        """Read declarations without validating or constructing the data network."""
        from deepmd.dpmodel.definition.constraints import (
            fitting_type_of,
        )
        from deepmd.dpmodel.options.model.fitting import (
            fitting_fields,
            fitting_output_kind,
        )

        source = f"data task {task!r} in {source}"
        branch = _selected_model(config["model"], task)
        fitting = branch.get("fitting_net", {})
        tag = fitting_fields.canonical_name(fitting_type_of(branch))
        kind = fitting_output_kind(tag)
        if kind in ("dos", "property"):
            fields = fitting_fields.get_argument(tag)
            fitting = fields.normalize_value(fitting)
            for key in ("property_name", "task_dim", "intensive", "numb_dos"):
                if key in fields.sub_fields:
                    fields.sub_fields[key].check(fitting)
        spin = branch.get("spin") is not None
        conditions = _conditions(branch, spin)
        if kind == "density":
            conditions["grid"] = GRID
        labels = {}
        if kind and branch.keys() & {"fitting_net", "descriptor", "type"}:
            labels = _labels(kind, fitting, spin)
            loss = (
                config.get("loss", {})
                if task is None
                else config.get("loss_dict", {}).get(task, {})
            )
            labels.update(_auxiliary_columns(kind, loss))
        for key in labels.keys() & conditions.keys():
            raise ValueError(
                f"Column {key!r} in {source} declares both {kind} {labels[key]} "
                f"and condition {conditions[key]}."
            )
        types = tuple(branch["type_map"]) if "type_map" in branch else None
        selected = None
        if types is not None and kind in TENSOR_READOUTS:
            excluded = branch.get("atom_exclude_types", ())
            selected = frozenset(t for i, t in enumerate(types) if i not in excluded)
        intensive = fitting.get("intensive") if kind == "property" else None
        return cls(source, kind, labels, conditions, types, selected, intensive)

    def check(
        self,
        key: str,
        spec: QuantitySpec,
        kind: str | None,
        session: Session,
        paths: tuple[Path, ...],
    ) -> str | None:
        """Reject incompatible declarations and defer missing reduction metadata."""
        if key in self.labels:
            stored, origin = self.labels[key], self.kind
        elif key in self.conditions:
            stored, origin = self.conditions[key], "condition"
        else:
            return None
        frame = kind == "property" and spec.row_axis is None
        source_mean = self.intensive if frame else None
        target_mean = session.intensive if frame else None
        compatible = (
            origin == kind
            and stored.axes == spec.axes
            and stored.value_kind == spec.value_kind
            and (stored.unit is None or spec.unit is None or stored.unit == spec.unit)
        )
        if compatible and source_mean == target_mean:
            return None
        sources = str(paths[0])
        if len(paths) > 1:
            sources += f" and {len(paths) - 1} other sources"
        message = (
            f"Column {key!r} in {sources} from {self.source} declares "
            f"{origin} {stored}, intensive={source_mean}. Model task "
            f"{session.task!r} declares {kind} {spec}, intensive={target_mean}."
        )
        if compatible and target_mean is None:
            return f"{message} Missing property reduction declaration."
        raise ValueError(message)


@dataclass(frozen=True)
class References:
    """A shared binding for source reads, prediction requests and reports."""

    names: Mapping[str, str]
    columns: Mapping[str, QuantitySpec]
    selected_types: Mapping[str, Sequence[int]]
    type_map: tuple[str, ...] | None
    weight: str | None
    unknown: Mapping[str, str]


def _reference_key(
    key: str, aliases: tuple[str, ...], declared: Mapping[str, QuantitySpec]
) -> str:
    """Match a site label or reserve the spelling left by a literal frame field."""
    if len(aliases) == 1:
        return key
    for alias in aliases:
        if alias in declared and declared[alias].row_axis is not None:
            return alias
    if key in declared:
        return next((k for k in aliases if k not in declared), key)
    return key


def bind_references(
    session: Session,
    outputs: Sequence[str],
    paths: tuple[Path, ...],
    data: DataTask | None = None,
    *,
    weighted_force: bool = False,
) -> References:
    """Bind literal names before assigning unclaimed atomic aliases."""
    declared = {} if data is None else data.conditions | data.labels
    target = dict(session.input_specs)
    for name, key in session.reference_columns.items():
        spec = session.output_specs[name]
        if key in target and target[key] != spec:
            raise ValueError(
                f"Model task {session.task!r} declares column {key!r} "
                f"as both {target[key]} and {spec}."
            )
        target[key] = spec
    if weighted_force:
        target["atom_pref"] = FORCE_WEIGHT
    candidates = column_names(target, True)
    names = {}
    compact = {}
    unknown = {}
    kind = session._declared_kind
    for key, spec in session.input_specs.items():
        if data is not None:
            data.check(key, spec, "condition", session, paths)
        declared.pop(key, None)

    def bind(key: str, *, check: bool) -> str:
        bound = _reference_key(key, candidates[key], declared)
        spec = target[key]
        if check and data is not None:
            error = data.check(bound, spec, kind, session, paths)
            if error is not None:
                unknown[bound] = error
        declared.setdefault(bound, spec)
        return bound

    for name, key in session.reference_columns.items():
        bound = bind(key, check=name in outputs)
        names[name] = bound
        if kind in TENSOR_READOUTS and target[key].row_axis == 0:
            # Without a declared selection only the full real-atom sequence
            # can be restored unambiguously. Never infer it from the predictor.
            selected = data.selected if data else None
            compact[bound] = tuple(
                i
                for i, element in enumerate(session.type_map)
                if selected is None or element in selected
            )
    weight = bind("atom_pref", check=True) if weighted_force else None
    return References(
        names, declared, compact, data.type_map if data else None, weight, unknown
    )
