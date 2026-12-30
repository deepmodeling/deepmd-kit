# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections.abc import (
    Callable,
)
from contextlib import (
    nullcontext,
)
from copy import (
    copy,
)
from typing import (
    Any,
)

from deepmd.backend.backend import (
    Backend,
)
from deepmd.config.branches import (
    OrderedDictTableWrapper,
    get_model_dict,
)
from deepmd.dpmodel.elements.configuration import (
    sort_element_type,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
)
from deepmd.infer.deep_eval import (
    DeepEval,
    DeepEvalBackend,
)
from deepmd.pretrained.registry import (
    resolve_model_source,
)

log = logging.getLogger(__name__)


def _head_loader(filename: str) -> Callable[[str | int], DeepEval | DeepEvalBackend]:
    """Bind inspection to one source, sharing checkpoint weights across heads."""
    source = resolve_model_source(str(filename))
    if not source.endswith(".pt"):
        return lambda head: DeepEval(source, head=head)

    from deepmd.pt_expt.checkpoint import (
        CheckpointPath,
    )

    checkpoint = CheckpointPath(source)
    evaluator = Backend.detect_backend_by_model(checkpoint)().deep_eval

    def load(head: str | int) -> DeepEvalBackend:
        # Each evaluator consumes its own path. A shallow copy shares the
        # probed model state without retaining optimizer state or copying tensors.
        return evaluator(
            copy(checkpoint),
            ModelOutputDef(FittingOutputDef([])),
            head=head,
            no_jit=True,
        )

    return load


def show(
    *,
    INPUT: str,
    ATTRIBUTES: list[str],
    **kwargs: Any,
) -> None:
    load = _head_loader(INPUT)
    with load(0) as model:
        model_params = model.get_model_def_script()
        _show_definition(model, model_params, ATTRIBUTES)
        if "observed-type" in ATTRIBUTES or "serialization-tree" in ATTRIBUTES:
            _show_heads(model, model_params, load, ATTRIBUTES)


def _show_definition(
    model: DeepEval | DeepEvalBackend,
    model_params: dict[str, Any],
    attributes: list[str],
) -> None:
    branches = model_params.get("model_dict")
    task = "multitask" if branches is not None else "singletask"
    log.info("This is a %s model", task)

    if "model-branch" in attributes:
        if branches is None:
            raise RuntimeError(
                "The 'model-branch' option requires a multitask model."
                " The provided model does not meet this criterion."
            )
        _, details = get_model_dict(branches)
        log.info(
            "Available model branches are %s, "
            "where 'RANDOM' means using a randomly initialized fitting net.",
            [*branches, "RANDOM"],
        )
        log.info(
            "Detailed information: \n%s", OrderedDictTableWrapper(details).as_table()
        )

    for option, key, label in (
        ("type-map", "type_map", "type_map"),
        ("descriptor", "descriptor", "descriptor parameter"),
        ("fitting-net", "fitting_net", "fitting_net parameter"),
    ):
        if option not in attributes:
            continue
        if branches is not None:
            for branch, params in branches.items():
                log.info("The %s of branch %s is %s", label, branch, params[key])
        elif key in model_params:
            log.info("The %s is %s", label, model_params[key])
        elif key == "type_map":
            log.info("The type_map is %s", model.get_type_map())
        else:
            log.warning(
                "%s parameters not available "
                "(model was not frozen with training config).",
                option.replace("-", " ").capitalize(),
            )

    if "size" in attributes:
        size_dict = model.get_model_size()
        suffix = " for a single branch model" if branches is not None else ""
        log.info("Parameter counts%s:", suffix)
        for key in sorted(size_dict):
            log.info("Parameters in %s: %s", key, f"{size_dict[key]:,}")


def _show_heads(
    first: DeepEval | DeepEvalBackend,
    model_params: dict[str, Any],
    load: Callable[[str | int], DeepEval | DeepEvalBackend],
    attributes: list[str],
) -> None:
    """Inspect each head once and retain only display text for the tree section."""
    show_observed = "observed-type" in attributes
    show_tree = "serialization-tree" in attributes
    branches = model_params.get("model_dict")
    if show_observed:
        scope = "each branch" if branches is not None else "this model"
        log.info("The observed types for %s: ", scope)
    if show_tree:
        from deepmd.dpmodel.serialization import (
            Node,
        )

    total: list[str] = []
    trees = {}
    definitions = branches if branches is not None else {None: model_params}
    for index, (branch, params) in enumerate(definitions.items()):
        observed = (
            params.get("info", {}).get("observed_type") if show_observed else None
        )
        if show_tree or observed is None:
            with nullcontext(first) if index == 0 else load(branch) as model:
                if show_observed and observed is None:
                    observed = model.get_observed_types()["observed_type"]
                if show_tree:
                    trees[branch] = str(Node.deserialize(model.serialize()))
        if show_observed:
            prefix = f"{branch}: " if branch is not None else ""
            log.info("%sNumber of observed types: %d ", prefix, len(observed))
            log.info("%sObserved types: %s ", prefix, observed)
            total.extend(observed)

    if show_observed and branches is not None:
        elements = sort_element_type(list(dict.fromkeys(total)))
        log.info("TOTAL number of observed types in the model: %d ", len(elements))
        log.info("TOTAL observed types in the model: %s ", elements)
    for branch, tree in trees.items():
        suffix = f" of branch {branch}" if branch is not None else ""
        log.info("Model serialization tree%s:\n%s", suffix, tree)
