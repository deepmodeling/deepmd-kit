# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections.abc import (
    Callable,
)
from contextlib import (
    nullcontext,
)
from typing import (
    Any,
)

from deepmd.config.branches import (
    OrderedDictTableWrapper,
    get_model_dict,
)
from deepmd.dpmodel.elements.configuration import (
    sort_element_type,
)
from deepmd.infer.deep_eval import (
    DeepEval,
    ModelEvaluator,
)
from deepmd.infer.reader import (
    resolve_model_path,
)

log = logging.getLogger(__name__)


def show(
    *,
    INPUT: str,
    ATTRIBUTES: list[str],
) -> None:
    """Inspect a model, loading checkpoint weights once across all tasks."""
    source = resolve_model_path(str(INPUT))
    if source.endswith(".pt"):
        from deepmd.pt_expt.checkpoint import (
            load_model_state,
        )
        from deepmd.pt_expt.infer.deep_eval import DeepEval as TorchEvaluator
        from deepmd.pt_expt.model.checkpoint import (
            restore_checkpoint,
        )

        state = load_model_state(source)
        selected = restore_checkpoint(state, 0)
        params = selected.script
        first = TorchEvaluator(selected.model.eval())

        def load(name: str) -> ModelEvaluator:
            return TorchEvaluator(restore_checkpoint(state, name).model.eval())
    else:
        load = None
        first = DeepEval(source)
        params = first.get_model_def_script()

    with first:
        _show_definition(first, params, ATTRIBUTES)
        if "observed-type" in ATTRIBUTES or "serialization-tree" in ATTRIBUTES:
            _show_heads(first, params, load, ATTRIBUTES)


def _show_definition(
    model: DeepEval | ModelEvaluator,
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
    first: DeepEval | ModelEvaluator,
    model_params: dict[str, Any],
    load: Callable[[str], ModelEvaluator] | None,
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
            if index and load is None:
                raise ValueError(
                    "Only training checkpoints can contain multiple heads."
                )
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
