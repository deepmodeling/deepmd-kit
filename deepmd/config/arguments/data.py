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

from .common import (
    make_link,
    supported_backends,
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


def _system_fields(
    systems: str, patterns: str, batch_size: str, auto_prob_note: str, sys_probs: str
) -> list[Argument]:
    doc_auto_prob_style = 'Determine the probability of systems automatically. The method is assigned by this key and can be\n\n\
- "prob_uniform" : each retained system supplies the same long-run share of sampled frames. This includes internal LMDB systems and corrects for differing batch frame counts.\n\n\
- "prob_sys_size" : the probability of a system is proportional to the number of batches in the system\n\n\
- "prob_sys_size;stt_idx:end_idx:weight;stt_idx:end_idx:weight;..." : the list of systems is divided into blocks. A block is specified by `stt_idx:end_idx:weight`, where `stt_idx` is the starting index of the system, `end_idx` is then ending (not including) index of the system, the probabilities of the systems in this block sums up to `weight`, and the relatively probabilities within this block is proportional to the number of batches in the system.'
    return [
        Argument("systems", [list[str], str], optional=False, default=".", doc=systems),
        Argument(
            "rglob_patterns",
            [list[str]],
            optional=True,
            default=None,
            doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
            + patterns,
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
    link_sys = make_link("systems", "training/training_data/systems")
    doc_systems = (
        "The data systems for training. "
        "This key can be a list or a str. "
        "When provided as a string, it can be a system directory path (containing 'type.raw') or a parent directory path to recursively search for all system subdirectories. "
        "When provided as a list, each string item is expanded recursively in input order. "
        "The JAX, PyTorch and PyTorch Exportable backends also recognize LMDB datasets, "
        "either directly or beneath a parent directory."
    )
    doc_patterns = (
        "The customized patterns used in `rglob` to collect all training systems. "
    )
    doc_batch_size = f'This key can be \n\n\
- list: the length of which is the same as the {link_sys}. The batch size of each system is given by the elements of the list.\n\n\
- int: all {link_sys} use the same batch size.\n\n\
- string "auto": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than 32.\n\n\
- string "auto:N": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than N.\n\n\
- string "mixed:N": the batch data will be sampled from all systems and merged into a mixed system with the batch size N. Only support the se_atten descriptor for TensorFlow backend.\n\n\
- string "max:N": automatically determines the batch size so that `batch_size * natoms` is at most `N`. `natoms` is the per-system atom count for npy data and the per-frame nloc for LMDB data. When a single system/frame already has more than `N` atoms, the batch size clamps to 1 and that batch will exceed `N`.\n\n\
- string "filter:N": the same as `"max:N"` but additionally drops data whose atom count exceeds `N`. For npy data this removes whole systems with natoms > `N`; for LMDB data this removes individual frames with nloc > `N`.\n\n\
- string "mix:N": LMDB data only. Frames of different atom counts share a batch, filled until the next frame would push the atom axis of the batch past `N`. How that axis is laid out follows from the model and needs no configuration of its own: a descriptor reading a flat node axis (the graph route of the PyTorch Exportable backend) takes the frames of a batch concatenated, so `N` counts real atoms and nothing is padded; every other descriptor takes them padded to the widest frame of the batch, so `N` counts the padded slots `nframes * max_nloc` and the shorter frames carry phantom atoms with `atype = -1` that the neighbor list, the model and the loss all skip. Unlike `"max:N"`, which leaves an under-filled batch whenever an nloc group is small, this keeps every batch close to `N` atoms. A lone frame with nloc > `N` still forms a batch of its own.\n\n\
If MPI is used, the value should be considered as the batch size per task.'
    doc_auto_prob_style = 'Determine the probability of systems automatically. The method is assigned by this key and can be\n\n\
- "prob_uniform" : each retained system supplies the same long-run share of sampled frames. This includes internal LMDB systems and corrects for differing batch frame counts.\n\n\
- "prob_sys_size" : the probability of a system is proportional to the number of batches in the system\n\n\
- "prob_sys_size;stt_idx:end_idx:weight;stt_idx:end_idx:weight;..." : the list of systems is divided into blocks. A block is specified by `stt_idx:end_idx:weight`, where `stt_idx` is the starting index of the system, `end_idx` is then ending (not including) index of the system, the probabilities of the systems in this block sums up to `weight`, and the relatively probabilities within this block is proportional to the number of batches in the system.'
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
        "A batch left without a valid frame is never trained on: under "
        "distributed training the pt backend skips that step on every rank, and "
        "the pt_expt backend draws the next batch on the rank concerned. "
        "Note: enabling this adds a geometric check per frame on the CPU side "
        "of the data pipeline, which may slow down training for large systems. "
        "To avoid the overhead, consider pre-cleaning the dataset instead."
    )

    args = [
        *_system_fields(
            doc_systems,
            doc_patterns,
            doc_batch_size,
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
            doc=supported_backends("pt", "pt_expt") + doc_min_pair_dist,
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
    link_sys = make_link("systems", "training/validation_data/systems")
    doc_systems = (
        "The data systems for validation. "
        "This key can be a list or a str. "
        "When provided as a string, it can be a system directory path (containing 'type.raw') or a parent directory path to recursively search for all system subdirectories. "
        "When provided as a list, each string item in the list is processed the same way as individual string inputs, i.e., each path can be a system directory or a parent directory to recursively search for all system subdirectories. "
        "The JAX, PyTorch and PyTorch Exportable backends also recognize LMDB datasets, "
        "including multiple LMDB paths and parent directories containing LMDB datasets."
    )
    doc_patterns = (
        "The customized patterns used in `rglob` to collect all validation systems. "
    )
    doc_batch_size = f'This key can be \n\n\
- list: the length of which is the same as the {link_sys}. The batch size of each system is given by the elements of the list.\n\n\
- int: all {link_sys} use the same batch size.\n\n\
- string "auto": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than 32.\n\n\
- string "auto:N": automatically determines the batch size so that the batch_size times the number of atoms in the system is no less than N.\n\n\
- string "max:N": automatically determines the batch size so that `batch_size * natoms` is at most `N`. `natoms` is the per-system atom count for npy data and the per-frame nloc for LMDB data. When a single system/frame already has more than `N` atoms, the batch size clamps to 1 and that batch will exceed `N`.\n\n\
- string "filter:N": the same as `"max:N"` but additionally drops data whose atom count exceeds `N`. For npy data this removes whole systems with natoms > `N`; for LMDB data this removes individual frames with nloc > `N`.\n\n\
- string "mix:N": LMDB data only. Frames of different atom counts share a batch, filled until the next frame would push the atom axis of the batch past `N`. How that axis is laid out follows from the model: a descriptor reading a flat node axis takes the frames of a batch concatenated, so `N` counts real atoms and nothing is padded; every other descriptor takes them padded to the widest frame of the batch, so `N` counts the padded slots `nframes * max_nloc` and the shorter frames carry phantom atoms that the neighbor list, the model and the loss all skip.'
    doc_auto_prob_style = 'Determine the probability of systems automatically. The method is assigned by this key and can be\n\n\
- "prob_uniform" : each retained system supplies the same long-run share of sampled frames. This includes internal LMDB systems and corrects for differing batch frame counts.\n\n\
- "prob_sys_size" : the probability of a system is proportional to the number of batches in the system\n\n\
- "prob_sys_size;stt_idx:end_idx:weight;stt_idx:end_idx:weight;..." : the list of systems is divided into blocks. A block is specified by `stt_idx:end_idx:weight`, where `stt_idx` is the starting index of the system, `end_idx` is then ending (not including) index of the system, the probabilities of the systems in this block sums up to `weight`, and the relatively probabilities within this block is proportional to the number of batches in the system.'
    doc_sys_probs = (
        "A list of float if specified. Should be of the same length as `systems`, "
        "specifying the probability of each system. Must be omitted when the "
        "validation data expands to multiple sources including LMDB."
    )
    doc_numb_btch = "An integer that specifies the number of batches to be sampled for each validation period."

    args = [
        *_system_fields(
            doc_systems,
            doc_patterns,
            doc_batch_size,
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
