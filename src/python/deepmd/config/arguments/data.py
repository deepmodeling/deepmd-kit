# SPDX-License-Identifier: LGPL-3.0-or-later
"""System selection, grouping and batch sizes for training and validation."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.data.config import (
    data_group_configs,
)


def _system_fields() -> list[Argument]:
    systems = (
        "One data path or a list of paths. Each path may name a system, an "
        "LMDB dataset or a parent directory. Directories are searched recursively "
        "in input order."
    )
    patterns = "Glob patterns used in recursive system discovery."
    batch_size = (
        "Frames per batch on each rank. Use an integer for every system or "
        "a list of integers in the order of the expanded ``systems`` paths. "
        "Use one of these strings to control how frames are grouped.\n\n"
        "- ``auto:N`` selects the smallest batch with at least N atoms. "
        "``auto`` uses 32.\n"
        "- ``max:N`` selects the largest batch with at most N atoms. A frame "
        "larger than N forms its own batch.\n"
        "- ``filter:N`` applies the same upper bound and drops oversized systems "
        "or individual oversized LMDB frames.\n"
        "- ``mixed:N`` draws N NumPy or HDF5 frames. Each frame draws its own "
        "system, so a system can appear more than once. For N above 1, all "
        "systems with positive probability must have the same boundary conditions.\n"
        "- ``mix:N`` combines LMDB frames of different sizes. Concatenated batches "
        "count stored atom slots, including existing padding. Rectangular batches "
        "count frames times the largest stored width. A frame larger than N "
        "forms its own batch."
    )
    doc_auto_prob_style = (
        "Choose a system for each batch, or for each frame with ``mixed:N``. "
        "``prob_uniform`` gives each retained system "
        "the same long-run share of sampled frames, accounting for different "
        "batch sizes. ``prob_sys_size`` samples NumPy or HDF5 systems in proportion "
        "to batch counts. Within an LMDB dataset, it uses retained frame counts. "
        "To assign a weight to each range of system indices, use "
        "``prob_sys_size;start:end:weight;...``. The end index is exclusive. "
        "For NumPy or HDF5, number systems in expanded order after ``filter:N`` "
        "and divide each range's weight in proportion to batch counts. For a "
        "single LMDB dataset, use the original system indices. Empty ranges "
        "are dropped and the remaining weights are normalized. "
        "If the group expands to multiple sources including LMDB, use only "
        "``prob_sys_size`` or ``prob_uniform``."
    )
    sys_probs = (
        "Specify one probability per retained NumPy or HDF5 system in expanded "
        "order after ``filter:N``. Probabilities apply per batch or, with ``mixed:N``, "
        "per frame. Negative entries share the remainder in proportion to batch "
        "counts. For groups containing LMDB, omit ``sys_probs`` and "
        "use ``auto_prob``. To weight sources separately during training, put "
        "them in separate ``training_data`` groups and set each group's ``prob``."
    )
    return [
        Argument("systems", [list[str], str], optional=False, default=".", doc=systems),
        Argument(
            "rglob_patterns",
            [list[str]],
            optional=True,
            default=None,
            doc=patterns,
        ),
        Argument(
            "batch_size",
            [list[int], int, str],
            optional=True,
            default="auto",
            doc=batch_size,
        ),
        Argument(
            "auto_prob",
            str,
            optional=True,
            default="prob_sys_size",
            doc=doc_auto_prob_style,
            alias=["auto_prob_style"],
        ),
        Argument(
            "sys_probs",
            list[float],
            optional=True,
            default=None,
            doc=sys_probs,
            alias=["sys_weights"],
        ),
    ]


def training_data_args() -> Argument:
    doc_min_pair_dist = (
        "Exclude frames with atom pairs closer than this distance in Å from "
        "training and data statistics. Validation is unaffected. Zero disables "
        "filtering. If no frames remain in a training batch, the affected "
        "process draws another batch. For large systems, filtering the data "
        "in advance avoids checking every frame during training."
    )
    args = [
        *_system_fields(),
        Argument(
            "min_pair_dist",
            float,
            optional=True,
            default=0.0,
            doc=doc_min_pair_dist,
        ),
        Argument(
            "prob",
            [float, None],
            optional=True,
            default=None,
            doc="The probability of selecting a training batch from this entire "
            "group. Applies when training_data is a list of group dictionaries. "
            "Assigned probabilities must be non-negative and sum to at most one. "
            "Groups without prob share the remaining probability in proportion "
            "to their batch counts. If every group specifies prob, their sum "
            "must be one. Within-group auto_prob and sys_probs remain independent.",
        ),
    ]

    doc_training_data = (
        "Training data configured as one dictionary or a nonempty list of group "
        "dictionaries. Each group has its own systems, batch_size and within-group "
        "sampling rules. Set ``prob`` to control the group's total probability."
    )
    return Argument(
        "training_data",
        [dict, list[dict]],
        optional=False,
        sub_fields=args,
        sub_variants=[],
        doc=doc_training_data,
    )


def validation_data_args() -> Argument:
    args = [
        *_system_fields(),
        Argument(
            "numb_btch",
            int,
            optional=True,
            default=1,
            doc="Positive number of batches sampled per validation.",
            extra_check=lambda x: type(x) is int and x > 0,
            extra_check_errmsg="must be a positive integer",
            alias=[
                "numb_batch",
            ],
        ),
    ]

    return Argument(
        "validation_data",
        dict,
        optional=True,
        default=None,
        sub_fields=args,
        sub_variants=[],
        doc="Use one validation data group. Set ``numb_btch`` to control how many "
        "batches are sampled per validation.",
    )


def normalize_training_groups(
    training: dict[str, Any], schema: Argument, *, multi_task: bool, check: bool
) -> None:
    """Apply the training-data schema to each element of a group list."""
    if not isinstance(training, dict):
        return
    if multi_task:
        data_dict = training.get("data_dict")
        if not isinstance(data_dict, dict):
            return
        tasks = data_dict.values()
        schema = schema.sub_fields["data_dict"]
    else:
        tasks = (training,)
    group_argument = schema.sub_fields["training_data"]
    for task in tasks:
        if not isinstance(task, dict):
            continue
        groups = task.get("training_data")
        if groups is None:
            continue
        data_group_configs(groups)
        if isinstance(groups, list):
            normalized = [
                group_argument.normalize_value(group, trim_pattern="_*")
                for group in groups
            ]
            if check:
                for group in normalized:
                    group_argument.check_value(group, strict=True)
            task["training_data"] = normalized
