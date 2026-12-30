# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model ownership, parameter sharing and checkpoint state."""

import json
import logging
from collections.abc import (
    Mapping,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import torch

from deepmd.config.branches import (
    DEFAULT_TASK_KEY,
)
from deepmd.config.multi_task import (
    parse_shared_type,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.nn.network import (
    WeightedLayer,
)
from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)
from deepmd.dpmodel.stats import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.neighbor.contact_clamp import (
    require_checkpoint_contact_records,
)

log = logging.getLogger(__name__)


def _weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Include frozen linear and normalization weights stored as buffers."""
    weights = dict(module.named_parameters(remove_duplicate=False))
    for path, layer in module.named_modules(remove_duplicate=False):
        if isinstance(layer, WeightedLayer) and not layer.trainable:
            weights.update(layer.named_buffers(prefix=path, recurse=False))
    return weights


def share_parameters(target: torch.nn.Module, source: torch.nn.Module) -> None:
    """Bind the registered weights of matching modules, preserving local state.

    Each parameter slot keeps its position in the target. Replacing a module
    instead would also replace its buffers, training mode and execution caches.
    """
    weights = _weights(source)
    local = _weights(target)
    if weights.keys() != local.keys():
        raise ValueError(
            "Shared modules require matching parameter names. "
            f"Unmatched slots: {sorted(weights.keys() ^ local.keys())}."
        )
    for name, value in weights.items():
        current = local[name]
        if (
            type(current) is not type(value)
            or current.shape != value.shape
            or current.dtype != value.dtype
            or current.requires_grad != value.requires_grad
        ):
            raise ValueError(
                f"Shared parameter {name!r} requires matching shape, "
                f"precision and trainability. Expected {tuple(value.shape)}, "
                f"{value.dtype}, requires_grad={value.requires_grad}, got "
                f"{tuple(current.shape)}, {current.dtype}, "
                f"requires_grad={current.requires_grad}."
            )
    for module in target.modules():
        if isinstance(module, Module):
            module._clear_inference_weights()
    for name, value in weights.items():
        path, _, slot = name.rpartition(".")
        setattr(target.get_submodule(path), slot, value)


def _shared_component(model: torch.nn.Module, name: str) -> tuple[str, Any]:
    """Resolve the component whose parameters participate in one link."""
    kind, index = parse_shared_type(name)
    if kind != "descriptor":
        return kind, get_atomic_model_attr(model, kind)
    descriptor = model.get_descriptor()
    return kind, descriptor if index is None else descriptor.descrpt_list[index]


def _select_owner(
    links: list[dict[str, Any]],
    owner_key: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select the link supplying shared weights without reordering the group."""
    if owner_key is None:
        return links[0], links[1:]
    matches = [
        (index, link)
        for index, link in enumerate(links)
        if link["model_key"] == owner_key
    ]
    if not matches:
        raise ValueError(
            f"Owner task {owner_key!r} is not a member of the shared group "
            f"{[link['model_key'] for link in links]}."
        )
    index, owner = min(matches, key=lambda item: int(item[1]["shared_level"]))
    return owner, [*links[:index], *links[index + 1 :]]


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
    links: list[dict[str, Any]],
    probabilities: Mapping[str, float],
) -> None:
    """Pool moments independently for each fully shared environment block."""
    from deepmd.execution.descriptors.base_descriptor import (
        EnvironmentDescriptor,
    )

    members = []
    for link in links:
        if int(link["shared_level"]) != 0:
            continue
        key = link["model_key"]
        kind, component = _shared_component(models[key], link["shared_type"])
        if kind == "descriptor" and component is not None:
            members.append((key, list(component.iter_leaf_descriptors())))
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
    links: list[dict[str, Any]],
    probabilities: dict[str, float],
    protection: float,
    resume: bool,
    owner_key: str | None = None,
) -> str | None:
    """Bind a group to its selected owner and return its component type on disk."""
    owner, peers = _select_owner(links, owner_key)
    key = owner["model_key"]
    owner_level = int(owner["shared_level"])
    kind, base = _shared_component(models[key], owner["shared_type"])
    if base is None:
        return None
    options = {} if kind == "descriptor" else {"protection": protection}
    scale = float(probabilities[key])
    for link in peers:
        target = link["model_key"]
        level = int(link["shared_level"])
        target_kind, component = _shared_component(models[target], link["shared_type"])
        if target_kind != kind:
            raise ValueError(
                f"Task {target!r} shares {target_kind!r}, but owner {key!r} "
                f"shares {kind!r}."
            )
        if level < owner_level:
            raise ValueError(
                f"Task {target!r} has sharing level {level}, below owner "
                f"{key!r} at level {owner_level}."
            )
        if component is None:
            continue
        # Parameters belong to the selected owner even when it is unsampled.
        # Only full sharing contributes statistics. A group with no sampled
        # tasks averages its observations with equal weights.
        ratio, scale = _stat_ratio(scale, float(probabilities[target]), level=level)
        component.share_params(base, level, model_prob=ratio, resume=resume, **options)
        log.info(
            "Shared parameters of %s.%s and %s.%s.",
            key,
            owner["shared_type"],
            target,
            link["shared_type"],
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
        self.shared_links: dict[str, Any] | None = None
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

    def bind_calibration_parameters(self, shared_links: dict[str, Any]) -> None:
        """Bind learned feature maps before measuring task-local output scales.

        Each task samples its own systems. Descriptors that calibrate their
        outputs from the initialized network must evaluate those systems
        with the weights that will participate in training.
        """
        for group in shared_links.values():
            links = group["links"]
            if len(links) < 2:
                continue
            owner, *targets = links
            kind, base = _shared_component(
                self.model[owner["model_key"]], owner["shared_type"]
            )
            if kind != "descriptor":
                continue
            for link in targets:
                if link["shared_level"] != 0:
                    continue
                _, descriptor = _shared_component(
                    self.model[link["model_key"]], link["shared_type"]
                )
                for replica, source in zip(
                    descriptor.iter_leaf_descriptors(),
                    base.iter_leaf_descriptors(),
                    strict=True,
                ):
                    replica.bind_calibration_parameters(source)

    def merge_descriptor_statistics(
        self,
        shared_links: dict[str, Any],
        model_key_prob_map: Mapping[str, float],
    ) -> None:
        """Pool environment moments across shared descriptors without aliasing weights.

        Fine-tuning with new atom types requires merged statistics for the
        unseen rows before each task transfers its own pretrained weights.
        Copying the merged buffers keeps every task's parameters and buffers
        independent until final owner binding.
        """
        for group in shared_links.values():
            links = group["links"]
            if len(links) >= 2:
                _merge_descriptor_group_statistics(
                    self.model, links, model_key_prob_map
                )

    def share_params(
        self,
        shared_links: dict[str, Any],
        model_key_prob_map: dict[str, float],
        data_stat_protect: float = DEFAULT_STAT_PROTECT,
        resume: bool = False,
        *,
        owners: Mapping[str, str] | None = None,
    ) -> None:
        """Share parameters between models following rules in shared_links.

        Parameters
        ----------
        shared_links : dict
            Sharing rules from ``preprocess_shared_params``.
        model_key_prob_map : dict
            Probability map for each model key (for fitting_net stat weighting).
        data_stat_protect : float
            Protection value for standard deviation computation.
        resume : bool
            Whether resuming from checkpoint.
        owners : Mapping[str, str] or None, optional
            Optional mapping from group name to the task key supplying the
            group's initial weights. Unlisted groups bind to their first link,
            preserving legacy checkpoint semantics and stored link order.
        """
        # The expanded script retains the branch configurations but loses
        # the references that determine parameter identity and optimizer order.
        groups = {}
        for name, group in shared_links.items():
            links = group["links"]
            if len(links) < 2:
                continue
            component = _bind_group(
                self.model,
                links,
                model_key_prob_map,
                data_stat_protect,
                resume,
                owner_key=None if owners is None else owners.get(name),
            )
            if component is None:
                continue
            # The configuration only resolves references. The bound owner
            # supplies the type unless a checkpoint already records its name.
            recorded = group.get("type")
            groups[name] = {
                "type": recorded if isinstance(recorded, str) else component,
                "links": deepcopy(links),
            }
        self.shared_links = groups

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
            state["shared_links"] = self.shared_links or {}
        return state
