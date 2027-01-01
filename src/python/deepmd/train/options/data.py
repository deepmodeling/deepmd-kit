# SPDX-License-Identifier: LGPL-3.0-or-later
"""System selection, grouping and batch sizes for training and validation."""

from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.config.sources import (
    BatchRule,
    DataConfig,
    is_batch_count,
    source_groups,
)
from deepmd.tensors.dtypes import (
    is_finite_number,
)
from deepmd.train.sampling.plan.probabilities import (
    group_probabilities,
    process_sys_probs,
    sampling_blocks,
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
        "- ``mixed:N`` draws N NPY frames. Each frame draws its own "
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
        "batch sizes. ``prob_sys_size`` samples NPY systems in proportion "
        "to batch counts. Within an LMDB dataset, it uses retained frame counts. "
        "To assign a weight to each range of system indices, use "
        "``prob_sys_size;start:end:weight;...``. The end index is exclusive. "
        "For NPY, number systems in expanded order after ``filter:N`` "
        "and divide each range's weight in proportion to batch counts. Systems "
        "outside the ranges receive zero weight. For a single LMDB dataset, use "
        "the original system indices. Each nonempty range needs positive weight. "
        "Frames within the listed ranges repeat as needed to approximate their "
        "relative weights. Each unlisted frame appears once per pass. "
        "Empty ranges are dropped and the remaining weights are normalized. "
        "If the group expands to multiple sources including LMDB, use only "
        "``prob_sys_size`` or ``prob_uniform``."
    )
    sys_probs = (
        "Specify one probability per retained NPY system in expanded "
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


class _TrainingData(Argument):
    """Traverse a single group or a list using the same fields and dargs path."""

    def __init__(self, fields: list[Argument], doc: str) -> None:
        super().__init__("training_data", [dict, list[dict]], fields, doc=doc)
        # dargs repeat=True also iterates over dictionary values. Only the
        # list form contains repeated groups.
        self._groups = Argument(self.name, list, fields, repeat=True)

    def traverse(self, argdict: dict, *args: Any, **kwargs: Any) -> None:
        if isinstance(argdict.get(self.name), list):
            self._groups.traverse(argdict, *args, **kwargs)
        else:
            super().traverse(argdict, *args, **kwargs)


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
    return _TrainingData(args, doc_training_data)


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


def validate_training_groups(training: dict[str, Any], *, multi_task: bool) -> None:
    """Validate batch counts and sampling rules before opening any dataset."""
    if not isinstance(training, dict):
        return
    tasks = training.get("data_dict", {}) if multi_task else {"": training}
    if not isinstance(tasks, dict):
        return
    for key, task in tasks.items():
        if not isinstance(task, dict):
            continue
        for name in ("training_data", "validation_data"):
            if task.get(name) is None:
                continue
            try:
                data_group_configs(task[name])
            except ValueError as err:
                path = f"training/data_dict/{key}" if multi_task else "training"
                raise ValueError(f"{path}/{name}: {err}") from err


def data_group_configs(config: DataConfig) -> list[Mapping[str, Any]]:
    """Validate groups and probabilities, returning a single mapping as a list."""
    groups = source_groups(config)
    for index, group in enumerate(groups):
        batch_size = group.get("batch_size", "auto")
        if isinstance(batch_size, str):
            BatchRule.parse(batch_size)
        else:
            counts = batch_size if isinstance(batch_size, list) else [batch_size]
            if not counts or not all(map(is_batch_count, counts)):
                raise ValueError(
                    f"Data group {index} batch_size requires a positive integer "
                    f"per system, got {batch_size!r}."
                )
        threshold = group.get("min_pair_dist", 0.0)
        if not is_finite_number(threshold):
            raise ValueError(
                f"Data group {index} min_pair_dist must be finite, got {threshold!r}."
            )
        weights = group.get("sys_probs")
        style = group.get("auto_prob")
        if weights is not None:
            # Actual batch counts only determine how unassigned systems
            # share the remainder after discovery.
            process_sys_probs(weights, [1] * len(weights))
        elif style not in (None, "prob_uniform", "prob_sys_size"):
            sampling_blocks(style)
    group_probabilities([1] * len(groups), [group.get("prob") for group in groups])
    return groups
