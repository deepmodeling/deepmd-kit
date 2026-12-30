# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixture-of-experts settings shared by descriptors and fitting networks."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel.nn.expert_route import (
    normalize_moe,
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
    defaults = normalize_moe({})
    assert defaults is not None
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
        "`dp moe-merge` cannot merge the model without the weights of "
        "its elements."
    )
    doc_router = "Shape of the router."
    doc_router_dim = "Width of the router."
    doc_router_layers = "Depth of the router: the number of its activation layers."
    return Argument(
        "moe",
        dict,
        [
            Argument(
                "n_experts",
                int,
                optional=True,
                default=defaults["n_experts"],
                doc=doc_n_experts,
            ),
            Argument(
                "element",
                [bool, list[str]],
                optional=True,
                default=defaults["element"],
                doc=doc_element,
            ),
            Argument(
                "mat_prob",
                float,
                optional=True,
                default=defaults["mat_prob"],
                doc=doc_mat_prob,
            ),
            Argument(
                "router",
                dict,
                [
                    Argument(
                        "dim",
                        int,
                        optional=True,
                        default=defaults["router"]["dim"],
                        doc=doc_router_dim,
                    ),
                    Argument(
                        "layers",
                        int,
                        optional=True,
                        default=defaults["router"]["layers"],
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
        doc=doc,
    )


def validate_moe_configuration(branch: dict[str, Any], task: str) -> None:
    """Check the expert routing inputs available to one task."""
    where = f" of branch '{task}'" if task else ""
    type_map = branch.get("type_map")
    for name in ("descriptor", "fitting_net"):
        component = branch.get(name)
        if not isinstance(component, dict) or component.get("moe") is None:
            continue
        charge_spin = name == "descriptor" and bool(component.get("add_chg_spin_ebd"))
        try:
            moe = normalize_moe(component["moe"], charge_spin=charge_spin)
        except ValueError as err:
            raise ValueError(f"`moe` of the {name}{where}: {err}") from err
        assert moe is not None
        if isinstance(moe["element"], list) and isinstance(type_map, list):
            unknown = sorted(set(moe["element"]) - set(type_map))
            if unknown:
                raise ValueError(
                    f"`moe.element` of the {name}{where} names {unknown}, "
                    "which the type map does not hold"
                )
        if name == "fitting_net" and component.get("dim_case_embd"):
            raise ValueError(
                f"The fitting network{where} configures `moe`, whose task is "
                "the branch itself. Leave `dim_case_embd` at 0."
            )
