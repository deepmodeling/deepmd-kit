# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixture-of-experts settings shared by descriptors and fitting networks."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from .common import (
    supported_backends,
)


def moe_argument(doc: str) -> Argument:
    """
    The ``moe`` section of a descriptor or of a fitting network.

    Parameters
    ----------
    doc : str
        Description of the section in the component that takes it.

    Returns
    -------
    Argument
        The section with its options, which both components share.
    """
    doc_n_experts = (
        "Number of experts that a router mixes for every atom. The router reads "
        "the task of the model and, when `element` gives elements weights of "
        "their own, the element of the atom. `0` uses no router."
    )
    doc_element = (
        "Elements with weights of their own. `true` gives them to every element "
        "of the type map and `false` to none; a list of element symbols gives "
        "them to the listed elements, and the other elements use the weights "
        "shared by all elements."
    )
    doc_mat_prob = (
        "Probability of merge-aware training (MAT): the fraction of the "
        "training frames that are computed as the model merged without "
        "`--elements` computes them, with the weights shared by all elements. "
        "MAT makes that merged model accurate for every element. With `0`, "
        "`dp --pt-expt moe-merge` cannot merge the model without the weights of "
        "its elements."
    )
    doc_router = "Shape of the router."
    doc_router_dim = "Width of the router."
    doc_router_layers = "Depth of the router: the number of its activation layers."
    return Argument(
        "moe",
        dict,
        [
            Argument("n_experts", int, optional=True, default=8, doc=doc_n_experts),
            Argument(
                "element",
                [bool, list[str]],
                optional=True,
                default=True,
                doc=doc_element,
            ),
            Argument(
                "mat_prob",
                float,
                optional=True,
                default=0.37,
                doc=doc_mat_prob,
            ),
            Argument(
                "router",
                dict,
                [
                    Argument("dim", int, optional=True, default=64, doc=doc_router_dim),
                    Argument(
                        "layers",
                        int,
                        optional=True,
                        default=1,
                        doc=doc_router_layers,
                    ),
                ],
                optional=True,
                default=None,
                doc=doc_router,
            ),
        ],
        optional=True,
        default=None,
        doc=supported_backends("pt_expt") + doc,
    )


def validate_moe_configuration(data: dict[str, Any]) -> None:
    """Validate the ``moe`` sections of every descriptor and fitting network.

    The shape of a section is checked by the normalizer the components
    themselves use, so an unusable configuration is refused before any model
    is built: unknown options, values out of range, a router with nothing to
    read, elements outside the type map, and MoE of a fitting network next
    to a case embedding.

    Raises
    ------
    ValueError
        If a ``moe`` section is unusable.
    """
    from deepmd.dpmodel.nn.expert_route import (
        normalize_moe,
    )

    model = data.get("model", {}) if isinstance(data, dict) else {}
    if not isinstance(model, dict):
        return
    branches = (
        {"": model} if "descriptor" in model else dict(model.get("model_dict", {}))
    )
    for key, branch in branches.items():
        if not isinstance(branch, dict):
            continue
        where = f" of branch '{key}'" if key else ""
        type_map = branch.get("type_map")
        for name in ("descriptor", "fitting_net"):
            component = branch.get(name)
            if not isinstance(component, dict) or component.get("moe") is None:
                continue
            # The router of a descriptor reads the charge/spin of a frame.
            charge_spin = name == "descriptor" and bool(
                component.get("add_chg_spin_ebd")
            )
            try:
                moe = normalize_moe(component["moe"], charge_spin=charge_spin)
            except ValueError as err:
                raise ValueError(f"`moe` of the {name}{where}: {err}") from err
            if isinstance(moe["element"], list) and isinstance(type_map, list):
                unknown = sorted(set(moe["element"]) - set(type_map))
                if unknown:
                    raise ValueError(
                        f"`moe.element` of the {name}{where} names {unknown}, "
                        "which the type map does not hold"
                    )
            if name == "fitting_net" and component.get("dim_case_embd"):
                raise ValueError(
                    f"the fitting network{where} configures `moe`, whose task is "
                    "the branch itself; leave `dim_case_embd` at 0"
                )
