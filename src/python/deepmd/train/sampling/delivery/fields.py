# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind model inputs, observations and derived fields to sampling requests."""

from typing import (
    Any,
)

from deepmd.atomistic.charge_state import (
    CHARGE_STATE_WIDTH,
)
from deepmd.atomistic.frames import (
    FrameRequirements,
)
from deepmd.data.reading.dataset import (
    BatchReader,
    Dataset,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)

# Selection metadata is independent of model inputs and references.
_SELECTION_KEYS = {"sid", "fid"}
# Keys that belong to model input (everything else is label).
# ``n_node`` is an input rather than a label: it states how a ragged batch's
# flat node axis divides into frames, which the model needs to read it at all.
_INPUT_KEYS = {
    "coord",
    "atype",
    "spin",
    "box",
    "fparam",
    "aparam",
    "charge_spin",
    "n_node",
}


def is_reserved_label(key: str) -> bool:
    """Return whether a frame label would replace an input or batch metadata."""
    return (
        key in _INPUT_KEYS
        or key in _SELECTION_KEYS
        or key
        in {
            "type",
            "natoms",
            "natoms_vec",
            "real_natoms_vec",
            "pair_margin",
            "numb_copy",
            "frame_mask",
        }
        or key.startswith("find_")
    )


# Frame observations may share names with structural fields, derived fields
# and Cartesian Hessians. Escaping the prefix itself keeps the mapping injective.
_LABEL_PREFIX = "label:"


def frame_label(name: str, width: int, *, must: bool = True) -> DataRequirementItem:
    """Bind one frame observation without changing the model's output name."""
    key = name
    if name in {"type", "pair_margin", "hessian"} or name.startswith(_LABEL_PREFIX):
        key = _LABEL_PREFIX + name
    if is_reserved_label(key):
        raise ValueError(
            f"Frame label {name!r} conflicts with a model input or batch metadata."
        )
    return DataRequirementItem(
        key, width, must=must, high_prec=True, source=name if name != key else None
    )


def restore_frame_labels(labels: dict[str, Any]) -> None:
    """Expose frame observations after type normalization and distance filtering."""
    for key in tuple(labels):
        if key.startswith(_LABEL_PREFIX):
            name = key.removeprefix(_LABEL_PREFIX)
            labels[name] = labels.pop(key)
            labels["find_" + name] = labels.pop("find_" + key)


def _is_model_input(key: str, batch: dict[str, Any]) -> bool:
    # Readers retain the point axis only for a frame-major query grid.
    # A frame property named "grid" has shape (nframes, task_dim).
    if key == "grid":
        return batch[key].ndim == 3
    return key in _INPUT_KEYS


ENERGY_LABEL = DataRequirementItem("energy", 1, high_prec=True)
FORCE_LABEL = DataRequirementItem("force", 3, atomic=True)
VIRIAL_LABEL = DataRequirementItem("virial", 9)
MAGNETIC_FORCE_LABEL = DataRequirementItem("force_mag", 3, atomic=True)
ENERGY_LABELS = (ENERGY_LABEL, FORCE_LABEL, VIRIAL_LABEL)
POPULATION_LABEL = DataRequirementItem(
    "atom_population", 2, atomic=True, must=True, high_prec=True
)
QUERY_GRID = DataRequirementItem(
    "grid", 3, must=True, high_prec=True, special_shape="frame_major"
)
DENSITY_LABEL = DataRequirementItem(
    "density", 1, must=True, high_prec=True, special_shape="frame_major"
)
ATOM_ENER_COEFF = DataRequirementItem(
    "atom_ener_coeff", 1, atomic=True, default=1.0, source_policy="default"
)


def condition_fields(
    *, dim_fparam: int, dim_aparam: int, has_charge_spin: bool, has_spin: bool
) -> tuple[DataRequirementItem, ...]:
    """Describe the model inputs before a workflow applies its missing-data policy."""
    fields = []
    if dim_fparam > 0:
        fields.append(DataRequirementItem("fparam", dim_fparam, must=True))
    if dim_aparam > 0:
        fields.append(DataRequirementItem("aparam", dim_aparam, atomic=True, must=True))
    if has_charge_spin:
        fields.append(
            DataRequirementItem(
                "charge_spin", CHARGE_STATE_WIDTH, must=True, high_prec=True
            )
        )
    if has_spin:
        fields.append(DataRequirementItem("spin", 3, atomic=True, must=True))
    return tuple(fields)


def min_pair_dist_requirement(min_pair_dist: float) -> DataRequirementItem | None:
    """
    Build the frame-filter requirement of a dataset's ``min_pair_dist``.

    Parameters
    ----------
    min_pair_dist : float
        The ``training_data.min_pair_dist`` value, a distance in Å. Zero or
        less leaves the dataset unfiltered.

    Returns
    -------
    DataRequirementItem or None
        The requirement of the derived ``pair_margin`` field, or None when no
        filter applies.
    """
    if min_pair_dist <= 0.0:
        return None
    # The default carries the filter distance in Å. The field holds each frame's
    # margin against that distance, a dimensionless ratio the filter compares
    # against one.
    return DataRequirementItem(
        "pair_margin",
        1,
        atomic=False,
        must=False,
        high_prec=True,
        default=min_pair_dist,
        source_policy="derived",
    )


def batch_columns(
    dataset: Dataset,
    requirements: dict[str, DataRequirementItem],
    type_map: tuple[str, ...] | None,
) -> BatchReader:
    """Resolve physical axes and bind one dataset read per training request."""
    conditions = {}
    columns = {}
    selected = {}
    precision = {}
    for key, requirement in requirements.items():
        if requirement.source_policy == "derived":
            continue
        name = requirement.source or key
        dtype = requirement.resolved_dtype
        if dtype.kind == "f":
            precision[{"coord": "positions", "box": "cell"}.get(name, name)] = (
                dtype.name
            )
        if key in {"coord", "box"}:
            continue
        spec = requirement.source_quantity
        if requirement.atomic and requirement.type_sel is not None:
            selected[name] = requirement.type_sel
        if name in {"fparam", "aparam", "spin", "charge_spin"} or (
            name == "grid" and requirement.special_shape == "frame_major"
        ):
            conditions[name] = spec
        else:
            columns[name] = spec
    return dataset.reader(
        type_map=type_map,
        frames=FrameRequirements(conditions=conditions, precision=precision),
        columns=columns,
        selected_types=selected,
    )
