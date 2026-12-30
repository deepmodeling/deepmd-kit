# SPDX-License-Identifier: LGPL-3.0-or-later
"""System selection, grouping and batch sizes for training and validation."""

import warnings
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.data.config import (
    data_group_configs,
)


def deprecate_argument_extra_check(key: str) -> Callable[[dict], bool]:
    """Generate an extra check to deprecate an argument in sub fields.

    Parameters
    ----------
    key : str
        The name of the deprecated argument.
    """

    def deprecate_something(data: dict | None) -> bool:
        if data is not None and key in data:
            warnings.warn(f"{key} has been removed and takes no effect.", FutureWarning)
            data.pop(key)
        return True

    return deprecate_something


def _system_fields(auto_prob_note: str, sys_probs: str) -> list[Argument]:
    systems = (
        "One data path or a list of paths. Each path may name a system, an "
        "LMDB dataset or a parent directory. Directories are searched recursively "
        "in input order."
    )
    patterns = "Glob patterns used in recursive system discovery."
    batch_size = (
        "Frames per batch on each rank. Use an integer for every system or "
        "a list of integers in the order of the expanded ``systems`` paths. "
        "String values set an atom budget per batch.\n\n"
        "- ``auto:N`` selects the smallest batch with at least N atoms. "
        "``auto`` uses 32.\n"
        "- ``max:N`` selects the largest batch with at most N atoms. A frame "
        "larger than N forms its own batch.\n"
        "- ``filter:N`` applies the same upper bound and drops oversized systems "
        "or individual oversized LMDB frames.\n"
        "- ``mix:N`` combines LMDB frames of different sizes. The budget counts "
        "real atoms for concatenated frames and includes padding for rectangular "
        "batches. A frame larger than N forms its own batch."
    )
    doc_auto_prob_style = (
        "Within-group sampling. ``prob_uniform`` gives each retained system "
        "the same long-run share of sampled frames, accounting for different "
        "batch sizes. ``prob_sys_size`` samples in proportion to batch counts. "
        "To assign a weight to each range of system indices, use "
        "``prob_sys_size;start:end:weight;...``. The end index is exclusive. "
        "Systems within a range share its weight in proportion to batch counts."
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
            doc=doc_auto_prob_style + auto_prob_note,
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
    doc_sys_probs = (
        "A list of float if specified. Should be of the same length as `systems`, "
        "specifying the probability of each system. A group expanding to multiple "
        "sources including LMDB must omit this option; use separate training_data "
        "groups with prob to assign source probabilities."
    )
    doc_min_pair_dist = (
        "Minimum pairwise atomic distance threshold in Å. "
        "Frames containing any atom pair closer than this distance are excluded "
        "from loss computation, as DFT labels for near-collision configurations "
        "are often unreliable. Set to 0 to disable (default). "
        "If filtering removes every frame in a batch, the affected rank draws the next batch. "
        "Note: enabling this adds a geometric check per frame on the CPU side "
        "of the data pipeline, which may slow down training for large systems. "
        "To avoid the overhead, consider pre-cleaning the dataset instead."
    )

    args = [
        *_system_fields(
            " When a group expands to multiple sources including LMDB, only "
            "prob_sys_size and prob_uniform are supported. Use separate groups to configure "
            "individual LMDB system probabilities.",
            doc_sys_probs,
        ),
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
        "sampling rules; prob optionally controls the group's total probability."
    )
    return Argument(
        "training_data",
        [dict, list[dict]],
        optional=True,
        sub_fields=args,
        sub_variants=[],
        doc=doc_training_data,
        extra_check=deprecate_argument_extra_check("set_prefix"),
    )


def validation_data_args() -> Argument:
    doc_sys_probs = (
        "A list of float if specified. Should be of the same length as `systems`, "
        "specifying the probability of each system. Must be omitted when the "
        "validation data expands to multiple sources including LMDB."
    )
    doc_numb_btch = "An integer that specifies the number of batches to be sampled for each validation period."

    args = [
        *_system_fields(
            " Only prob_sys_size and prob_uniform are supported when systems expands to "
            "multiple sources including LMDB.",
            doc_sys_probs,
        ),
        Argument(
            "numb_btch",
            int,
            optional=True,
            default=1,
            doc=doc_numb_btch,
            alias=[
                "numb_batch",
            ],
        ),
    ]

    doc_validation_data = "Configurations of validation data. Similar to that of training data, except that a `numb_btch` argument may be configured"
    return Argument(
        "validation_data",
        dict,
        optional=True,
        default=None,
        sub_fields=args,
        sub_variants=[],
        doc=doc_validation_data,
        extra_check=deprecate_argument_extra_check("set_prefix"),
    )


def normalize_training_groups(
    training: dict[str, Any], schema: Argument, *, multi_task: bool, check: bool
) -> None:
    """Apply the training-data schema to each element of a group list."""
    if multi_task:
        tasks = training.get("data_dict", {}).values()
        schema = schema.sub_fields["data_dict"]
    else:
        tasks = (training,)
    group_argument = schema.sub_fields["training_data"]
    for task in tasks:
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
