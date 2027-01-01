# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model ownership, parameter sharing and checkpoint state."""

import json
import logging
from collections.abc import (
    Mapping,
    Sequence,
)
from typing import (
    Any,
)

import torch

from deepmd.config.branches import (
    DEFAULT_TASK_KEY,
)
from deepmd.config.multi_task import (
    SHARED_COMPONENTS,
    SharedGroup,
    SharedReference,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinModelBase,
)
from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)
from deepmd.execution.neighbor.contact_clamp import (
    require_checkpoint_contact_records,
)

log = logging.getLogger(__name__)


def _shared_component(
    models: Mapping[str, torch.nn.Module],
    ref: SharedReference,
    *,
    expected: str | None = None,
) -> tuple[str, Any]:
    """Resolve a sharing reference against the task's effective model definition."""
    if ref.field not in SHARED_COMPONENTS:
        raise ValueError(f"Unknown shared component {ref.field!r}.")
    if expected is not None and ref.field != expected:
        raise ValueError(
            f"Task {ref.task!r} shares {ref.field!r}, expected {expected!r}."
        )
    model = models[ref.task]
    if ref.field != "descriptor":
        if ref.index is not None:
            raise ValueError(
                f"Task {ref.task!r} cannot index non-descriptor component {ref.field!r}."
            )
        return ref.field, get_atomic_model_attr(model, ref.field)
    descriptor = model.get_descriptor()
    if ref.index is None:
        return ref.field, descriptor
    children = getattr(descriptor, "descrpt_list", ())
    if ref.index < 0 or ref.index >= len(children):
        raise ValueError(
            f"Task {ref.task!r} has no hybrid descriptor at index {ref.index}."
        )
    return ref.field, children[ref.index]


def eligible_owners(
    models: Mapping[str, torch.nn.Module], links: Sequence[SharedReference]
) -> list[SharedReference]:
    """Find the references that can supply all shared weights in recorded order.

    Only a lowest-level reference covers every requested parameter. Spin-free
    replicas can receive a native-spin backbone but cannot supply its
    magnetic layers.
    """
    level = min(ref.level for ref in links)
    eligible = [ref for ref in links if ref.level == level]
    magnetic = [
        ref
        for ref in eligible
        if level == 0
        and ref.field == "descriptor"
        and ref.index is None
        and isinstance(models[ref.task], NativeSpinModelBase)
    ]
    return magnetic or eligible


def _select_owner(
    models: Mapping[str, torch.nn.Module],
    links: Sequence[SharedReference],
    owner_key: str | None = None,
) -> tuple[SharedReference, list[SharedReference]]:
    """Select the reference supplying shared weights without reordering the group."""
    candidates = eligible_owners(models, links)
    for owner in candidates:
        if owner_key is None or owner.task == owner_key:
            return owner, [ref for ref in links if ref is not owner]
    raise ValueError(
        f"Owner task {owner_key!r} must be a member of the shared group at "
        f"level {candidates[0].level}. Eligible tasks are "
        f"{[ref.task for ref in candidates]}."
    )


def _stat_ratio(
    scale: float, probability: float, *, level: int = 0
) -> tuple[float | None, float]:
    """Return the relative weight for the next task and the updated base scale."""
    if scale:
        return probability / scale, scale
    if probability and level == 0:
        return None, probability
    return 1.0, scale


def _merge_environment_blocks(
    blocks: list[tuple[str, Any]],
    probabilities: Mapping[str, float],
) -> None:
    """Pool environment moments across sampled blocks without aliasing buffers."""
    from deepmd.dpmodel.stats.env_mat import (
        merge_env_stat,
    )

    # Full sharing binds only blocks matching the owner's slot layout.
    # A block outside that layout must not determine the probability scale.
    sel = blocks[0][1].get_sel()
    sampled = [
        (key, block)
        for key, block in blocks
        if getattr(block, "stats", None) is not None and block.get_sel() == sel
    ]
    if len(sampled) < 2:
        return
    (base_key, base), *peers = sampled
    scale = float(probabilities[base_key])
    for target_key, block in peers:
        ratio, scale = _stat_ratio(scale, float(probabilities[target_key]))
        merge_env_stat(base, block, ratio)
    # During fine-tuning the independent target buffers must survive the
    # subsequent transfer of task-specific weights and pre-existing rows.
    mean, stddev = base.get_stat_mean_and_stddev()
    with torch.no_grad():
        for _, block in peers:
            target_mean, target_stddev = block.get_stat_mean_and_stddev()
            if target_mean is not mean:
                target_mean.copy_(mean)
                target_stddev.copy_(stddev)


def _merge_descriptor_group_statistics(
    models: torch.nn.ModuleDict,
    links: Sequence[SharedReference],
    probabilities: Mapping[str, float],
) -> None:
    """Pool moments independently for each fully shared environment block."""
    from deepmd.execution.descriptors.base_descriptor import (
        EnvironmentDescriptor,
    )

    members = []
    for ref in links:
        if ref.level != 0:
            continue
        kind, component = _shared_component(models, ref)
        if kind == "descriptor" and component is not None:
            members.append((ref.task, list(component.iter_leaf_descriptors())))
    if len(members) < 2:
        return
    keys, descriptors = zip(*members, strict=True)
    for leaves in zip(*descriptors, strict=True):
        if not isinstance(leaves[0], EnvironmentDescriptor):
            continue
        blocks = (leaf._environment_blocks() for leaf in leaves)
        for group in zip(*blocks, strict=True):
            _merge_environment_blocks(
                list(zip(keys, group, strict=True)), probabilities
            )


def _bind_group(
    models: torch.nn.ModuleDict,
    links: Sequence[SharedReference],
    probabilities: Mapping[str, float],
    resume: bool,
    owner_key: str | None = None,
) -> str | None:
    """Bind a group to its selected owner and return its component type on disk."""
    owner, peers = _select_owner(models, links, owner_key)
    kind, base = _shared_component(models, owner)
    if base is None:
        return None
    scale = float(probabilities[owner.task])
    for ref in peers:
        _, component = _shared_component(models, ref, expected=kind)
        if component is None:
            continue
        # Parameters belong to the selected owner even when it is unsampled.
        # Only full sharing contributes statistics. A group with no sampled
        # tasks averages its observations with equal weights.
        ratio, scale = _stat_ratio(
            scale, float(probabilities[ref.task]), level=ref.level
        )
        component.share_params(base, ref.level, model_prob=ratio, resume=resume)
        log.info(
            "Shared parameters of %s.%s and %s.%s.",
            owner.task,
            owner.shared_type,
            ref.task,
            ref.shared_type,
        )
    if kind == "descriptor" and not resume:
        _merge_descriptor_group_statistics(models, [owner, *peers], probabilities)
    return type(base).__name__


def _checkpoint_branch(
    model: torch.nn.Module, params: dict[str, Any]
) -> dict[str, Any]:
    """Record the effective property statistics mode for programmatic inputs."""
    head = params.get("fitting_net")
    if isinstance(head, dict) and getattr(model, "output_kind", None) == "property":
        head = {
            **head,
            "distinguish_types": model.get_fitting_net().get_distinguish_types(),
        }
        return {**params, "fitting_net": head}
    return params


class ModelState(torch.nn.Module):
    """Registered model branches and their persistent checkpoint metadata.

    The scheduler and optimizer state determine the learning rate.
    The checkpoint field ``train_infos.lr`` may be stale.
    """

    def __init__(
        self,
        model: torch.nn.Module | dict[str, torch.nn.Module],
        model_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.register_load_state_dict_pre_hook(require_checkpoint_contact_records)
        self._shared_records: dict[str, dict[str, Any]] = {}
        self.model_params = model_params if model_params is not None else {}
        self.train_infos: dict[str, Any] = {"lr": 0, "step": 0}
        self.multi_task = isinstance(model, dict)
        self.model = torch.nn.ModuleDict(
            model if self.multi_task else {DEFAULT_TASK_KEY: model}
        )

    @property
    def branches(self) -> torch.nn.Module | dict[str, torch.nn.Module]:
        """Present model parameters with task names only for a named script.

        An unnamed model and a named task called ``Default`` share a wrapper
        path but have distinct parameter names in a moving-average record.
        """
        if self.multi_task:
            return dict(self.model.items())
        return self.model[DEFAULT_TASK_KEY]

    def prepare_shared_parameters(
        self, shared_links: Mapping[str, SharedGroup], *, calibrate: bool
    ) -> None:
        """Check shared weights before sampling and bind fresh feature maps.

        Each task samples its own systems. Descriptors that calibrate their
        outputs from the initialized network must evaluate those systems
        with the weights that will participate in training.
        """
        for group in shared_links.values():
            links = group.links
            owner, targets = _select_owner(self.model, links)
            kind, base = _shared_component(self.model, owner)
            if base is None:
                continue
            for ref in targets:
                _, component = _shared_component(self.model, ref, expected=kind)
                if component is None:
                    continue
                validate = getattr(component, "validate_sharing", None)
                if validate is not None:
                    validate(base, ref.level)
                if kind == "descriptor" and calibrate and ref.level == 0:
                    component.bind_calibration_parameters(base)

    def merge_descriptor_statistics(
        self,
        shared_links: Mapping[str, SharedGroup],
        model_key_prob_map: Mapping[str, float],
    ) -> None:
        """Pool environment moments across shared descriptors without aliasing weights.

        Fine-tuning with new atom types requires merged statistics for the
        unseen rows before each task transfers its own pretrained weights.
        Copying the merged buffers keeps every task's parameters and buffers
        independent until final owner binding.
        """
        for group in shared_links.values():
            _merge_descriptor_group_statistics(
                self.model, group.links, model_key_prob_map
            )

    def share_params(
        self,
        shared_links: Mapping[str, SharedGroup],
        model_key_prob_map: Mapping[str, float],
        resume: bool = False,
        *,
        owners: Mapping[str, str] | None = None,
    ) -> None:
        """Share parameters between models following rules in shared_links.

        Parameters
        ----------
        shared_links : Mapping[str, SharedGroup]
            Sharing groups from ``preprocess_shared_params`` or a decoded checkpoint.
        model_key_prob_map : Mapping[str, float]
            Probability map for each model key (for fitting_net stat weighting).
        resume : bool
            Whether resuming from checkpoint.
        owners : Mapping[str, str] or None, optional
            Optional mapping from group name to the task key supplying the
            group's initial weights. Unlisted groups bind to their first
            eligible reference without changing the stored link order.
        """
        # The expanded script retains the branch configurations but loses
        # the references that determine parameter identity and optimizer order.
        records = {}
        for name, group in shared_links.items():
            links = group.links
            component = _bind_group(
                self.model,
                links,
                model_key_prob_map,
                resume,
                owner_key=None if owners is None else owners.get(name),
            )
            if component is not None:
                records[name] = group.to_checkpoint(component)
        self._shared_records = records

    def set_extra_state(self, state: dict) -> None:
        self.model_params = state.get("model_params", {})
        self.train_infos = state.get("train_infos", {"lr": 0, "step": 0})

    def _checkpoint_params(self) -> dict[str, Any]:
        """Include the calibrated property statistics mode in each definition."""
        params = self.model_params
        if "model_dict" in params:
            branches = {
                key: _checkpoint_branch(self.model[key], branch)
                for key, branch in params["model_dict"].items()
            }
            params = {**params, "model_dict": branches}
        elif not self.multi_task:
            params = _checkpoint_branch(self.model[DEFAULT_TASK_KEY], params)
        return params

    def record_observed_types(self, observed: dict[str, list[str] | None]) -> None:
        """Keep physical element names in the live and saved task definitions.

        An explicit declaration takes precedence over the statistics or
        restart record. A zero output bias alone cannot identify absent types.
        """
        params = self._checkpoint_params()
        branches = params.get("model_dict", {DEFAULT_TASK_KEY: params})
        for key, branch in branches.items():
            info = branch.get("info", {})
            names = info.get("observed_type")
            if names is None:
                names = observed.get(key)
            if names is None:
                continue
            model = self.model[key]
            physical = set(model.get_type_map())
            elements = [name for name in names if name in physical]
            info = {**info, "observed_type": elements}
            branches[key] = {**branch, "info": info}
            model.model_def_script = json.dumps(branches[key])
        self.model_params = params if self.multi_task else branches[DEFAULT_TASK_KEY]

    def get_extra_state(self) -> dict:
        state = {
            "model_params": self._checkpoint_params(),
            "train_infos": self.train_infos,
        }
        # A switched model's parent owns the bias. The learned term alone
        # determines whether the isolated reference is subtracted.
        references = {
            key: model.get_fitting_net().vacuum_ref
            for key, model in self.model.items()
            if isinstance(
                getattr(model, "atomic_model", None), DPZBLLinearEnergyAtomicModel
            )
        }
        if references:
            state["srtab_vacuum_ref"] = references
        if self.multi_task:
            state["shared_links"] = self._shared_records
        return state
