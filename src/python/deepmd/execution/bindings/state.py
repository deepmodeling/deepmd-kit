# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model ownership, parameter sharing and checkpoint state."""

import logging
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from copy import (
    deepcopy,
)
from itertools import (
    chain,
)
from typing import (
    Any,
    Self,
)

import numpy as np
import torch

from deepmd.checkpoint.definition import (
    MODEL_VERSION,
)
from deepmd.config.factory import (
    prepare_model_config,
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
from deepmd.dpmodel.options.composition import (
    TASK_OPTIONS,
)
from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)
from deepmd.execution.neighbor.contact_clamp import (
    require_checkpoint_contact_records,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)

log = logging.getLogger(__name__)


def _overlap(left: torch.Tensor, right: torch.Tensor, start: int, end: int) -> bool:
    """Check intersecting byte ranges for common elements, including strided views."""
    if left.is_contiguous() and right.is_contiguous():
        return True
    # Use only layout information. The shared byte range can reside on a device.
    space = np.empty(end - start, dtype=np.uint8)

    def view(tensor: torch.Tensor) -> np.ndarray:
        width = tensor.element_size()
        return np.ndarray(
            tensor.shape,
            dtype=f"V{width}",
            buffer=space,
            offset=tensor.data_ptr() - start,
            strides=tuple(s * width for s in tensor.stride()),
        )

    return np.shares_memory(view(left), view(right))


def _check_distinct_storage(models: torch.nn.ModuleDict) -> None:
    """Reject separate writable tensors covering the same bytes before calibration."""
    spans = []
    for name, value in chain(models.named_parameters(), models.named_buffers()):
        if not value.numel() or value.is_meta:
            continue
        start = value.data_ptr()
        extent = 1 + sum(
            (size - 1) * stride
            for size, stride in zip(value.shape, value.stride(), strict=True)
        )
        end = start + extent * value.element_size()
        spans.append((str(value.device), start, end, name, value))

    active = []
    for device, start, end, name, value in sorted(spans):
        active = [item for item in active if item[0] == device and item[2] > start]
        for _, offset, limit, peer, other in active:
            if _overlap(value, other, offset, max(end, limit)):
                raise ValueError(
                    f"Distinct model tensors {peer!r} and {name!r} overlap in storage. "
                    "Share the same tensor or allocate independent values."
                )
        active.append((device, start, end, name, value))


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
        parent, _, child = ref.field.partition(".")
        component = get_atomic_model_attr(model, parent)
        if child:
            component = getattr(component, child, None)
            if component is None:
                raise ValueError(f"Task {ref.task!r} has no component {ref.field!r}.")
        return ref.field, component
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
        self._shared_records: dict[str, dict[str, Any]] | None = {}
        self.model_params = model_params if model_params is not None else {}
        self.train_infos: dict[str, Any] = {"lr": 0, "step": 0}
        self.multi_task = isinstance(model, dict)
        self.model = torch.nn.ModuleDict(
            model if self.multi_task else {DEFAULT_TASK_KEY: model}
        )
        # A training wrapper also supplies the task metadata and the original
        # table paths. Bind them before any calibration or row selection.
        if model_params:
            branches = model_params.get("model_dict", {DEFAULT_TASK_KEY: model_params})
            for key, branch in branches.items():
                if "preset" in branch:
                    # A live model owns its resolved architecture even if the
                    # preset catalog changes. A bare tensor import only has
                    # the construction options supplied by its caller.
                    resolved = getattr(self.model[key], "definition", None)
                    if resolved is None:
                        resolved = prepare_model_config(branch)
                    metadata = {
                        field: branch[field]
                        for field in (*TASK_OPTIONS, "info")
                        if field in branch
                    }
                    branch = {**resolved, **metadata}
                self.model[key].definition = deepcopy(branch)
        if self.multi_task:
            _check_distinct_storage(self.model)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        """Convert shared buffers and parameters once across the task collection."""
        if not recurse or not self.multi_task:
            return super()._apply(fn, recurse=recurse)
        slots: dict[torch.Tensor, list[tuple[torch.nn.Module, str]]] = {}
        for module in self.modules():
            for name, value in chain(
                module.named_parameters(recurse=False, remove_duplicate=False),
                module.named_buffers(recurse=False, remove_duplicate=False),
            ):
                slots.setdefault(value, []).append((module, name))
        shared = {value: uses for value, uses in slots.items() if len(uses) > 1}
        del slots
        converted = {}

        def convert(value: torch.Tensor) -> torch.Tensor:
            if value not in shared:
                return fn(value)
            if value not in converted:
                converted[value] = fn(value)
            return converted[value]

        super()._apply(convert)
        # PyTorch can wrap the same converted tensor in a distinct Parameter
        # at each location when the destination uses a different storage type.
        for (owner, name), *peers in shared.values():
            value = getattr(owner, name)
            for module, slot in peers:
                if getattr(module, slot) is not value:
                    setattr(module, slot, value)
        return self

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
        """Include effective component settings in each task definition."""
        branches = {
            key: getattr(model, "definition", {}) for key, model in self.model.items()
        }
        if self.multi_task:
            return {**self.model_params, "model_dict": branches}
        return branches[DEFAULT_TASK_KEY]

    def record_observed_types(self, observed: dict[str, list[str] | None]) -> None:
        """Keep physical element names in the live and saved task definitions.

        An explicit declaration takes precedence over the statistics or
        restart record. A zero output bias alone cannot identify absent types.
        """
        for key, model in self.model.items():
            names = model.atomic_model.observed_type
            if names is None:
                names = observed.get(key)
            if names is not None:
                elements = set(model.get_type_map())
                model.atomic_model.observed_type = [x for x in names if x in elements]
        self.model_params = self._checkpoint_params()

    def tensor_references(
        self,
        recorded: Mapping[str, str] | None = None,
        included: Collection[str] | None = None,
    ) -> dict[str, str]:
        """Use the first selected path for each live or archived tensor identity."""
        owners: dict[int | str, str] = {}
        references = {}
        for path, module in self.model.named_modules(
            prefix="model", remove_duplicate=False
        ):
            tensors = chain(
                module.named_parameters(recurse=False, remove_duplicate=False),
                module.named_buffers(recurse=False, remove_duplicate=False),
            )
            for field, tensor in tensors:
                if field in module._non_persistent_buffers_set:
                    continue
                name = f"{path}.{field}"
                if included is not None and name not in included:
                    continue
                identity = id(tensor) if recorded is None else recorded.get(name, name)
                owner = owners.setdefault(identity, name)
                if owner != name:
                    references[name] = owner
        return references

    def restore_references(
        self,
        recorded: Mapping[str, str],
        *,
        included: Collection[str] | None = None,
    ) -> None:
        """Bind explicit tensor identities or verify the declared component groups."""
        from deepmd.checkpoint.tasks import (
            bind_references,
        )

        if not self._shared_records:
            bind_references(dict(self.model.items()), recorded)
            return
        actual = self.tensor_references(included=included)
        expected = self.tensor_references(recorded, included)
        if actual != expected:
            name = min(actual.items() ^ expected.items())[0]
            raise ValueError(
                f"Conflicting checkpoint shared_links and references at {name!r}. "
                f"The component binds to {actual.get(name, name)!r}, "
                f"but the archive identifies {expected.get(name, name)!r}."
            )

    def get_extra_state(self) -> dict:
        state = {
            "model_version": MODEL_VERSION,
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
            if self._shared_records is not None:
                state["shared_links"] = self._shared_records
            if aliases := self.tensor_references():
                state["references"] = aliases
        return state


class TaskModels(ModelState):
    """Ordered restored tasks with their shared parameters and source definition."""

    def __init__(
        self,
        models: torch.nn.Module | dict[str, torch.nn.Module],
        definition: dict[str, Any],
        shared_links: Mapping[str, SharedGroup] | None = None,
    ) -> None:
        super().__init__(models, definition)
        if shared_links is None:
            # An absent declaration cannot establish that tasks are independent.
            self._shared_records = None
            return
        groups = {}
        for key, group in shared_links.items():
            links = tuple(ref for ref in group.links if ref.task in self.model)
            if len(links) > 1:
                groups[key] = SharedGroup(links)
        # The archived statistics already include the contributions of all tasks.
        self.share_params(groups, dict.fromkeys(self.model, 1.0), resume=True)

    @property
    def shared_links(self) -> dict[str, SharedGroup] | None:
        """Return the ordered uses of each component when sharing was recorded."""
        if self._shared_records is None:
            return None
        return {
            name: SharedGroup.from_checkpoint(record)
            for name, record in self._shared_records.items()
        }

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: "TaskModels | None" = None,
    ) -> None:
        """Replace the selected tasks together, preserving their shared weights.

        Parameters
        ----------
        type_map
            Common target elements in row order.
        model_with_new_type_stat
            Optional statistics sources indexed by the same task names.

        Notes
        -----
        Each branch owns its exclusions, references and conditioning. Stage
        the new rows before rebinding shared layers so a rejected composition
        leaves every task in its original order.
        """
        from deepmd.checkpoint.tasks import (
            bind_references,
        )

        staged = deepcopy(self.model)
        for name, model in staged.items():
            donor = (
                None
                if model_with_new_type_stat is None
                else model_with_new_type_stat[name]
            )
            model.change_type_map(type_map, donor)
        if groups := self.shared_links:
            probabilities = dict.fromkeys(staged, 1.0)
            for group in groups.values():
                _bind_group(staged, group.links, probabilities, resume=True)
        else:
            bind_references(dict(staged.items()), self.tensor_references())
        self.model = staged
        # The expanded tasks own the settings. The shared input declarations
        # can still refer to element positions in the source type map.
        self.model_params = self._checkpoint_params()
        self.model_params.pop("shared_dict", None)

    def __iter__(self) -> Iterator[str]:
        return iter(self.model)

    def __len__(self) -> int:
        return len(self.model)

    def __getitem__(self, key: str) -> torch.nn.Module:
        return self.model[key]

    def keys(self) -> Iterable[str]:
        return self.model.keys()

    def values(self) -> Iterable[torch.nn.Module]:
        return self.model.values()

    def items(self) -> Iterable[tuple[str, torch.nn.Module]]:
        return self.model.items()
