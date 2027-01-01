# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixture-of-experts settings shared by descriptors and fitting networks."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.dpmodel.nn.experts.configuration import (
    normalize_moe,
)


def moe_argument(doc: str) -> Argument:
    """Declare expert settings shared by descriptors and fitting networks."""
    defaults = normalize_moe({})
    assert defaults is not None
    doc_n_experts = (
        "Number of experts the router mixes for each atom. Set to 0 to disable routing."
    )
    doc_element = (
        "Use ``true`` for element-specific weights for every element in the type "
        "map, or ``false`` for shared weights only. A list of element symbols "
        "gives only those elements their own weights. Other elements use the "
        "shared weights."
    )
    doc_mat_prob = (
        "Merge-aware training (MAT) uses shared weights in place of element-specific "
        "weights for each frame with probability ``mat_prob`` in [0, 1). At zero, use "
        "``--elements`` when merging a model with element-specific weights. Keep the "
        "weights of every element you plan to use, or pass ``--elements all``."
    )
    doc_router = "Network that computes the expert mixing weights."
    doc_router_dim = (
        "Width of the condition embedding and hidden layers. Must be positive."
    )
    doc_router_layers = "Number of SiLU activations before computing the expert weights. Must be positive."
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
        doc=doc + " Each model branch defines a task. Use an empty dictionary for the "
        "default expert settings. Run ``dp moe-merge`` before freezing.",
    )


def validate_moe_configuration(
    component: dict[str, Any], type_map: list[str] | None, path: str
) -> None:
    """Validate one router and the element slots of a freshly initialized network."""
    if component.get("moe") is None:
        return
    try:
        moe = normalize_moe(
            component["moe"], charge_spin=bool(component.get("add_chg_spin_ebd"))
        )
    except ValueError as err:
        raise ValueError(f"{path}.moe: {err}") from err
    assert moe is not None
    if isinstance(moe["element"], list) and type_map is not None:
        unknown = sorted(set(moe["element"]) - set(type_map))
        if unknown:
            raise ValueError(
                f"{path}.moe.element contains elements absent from type_map: {unknown}."
            )
    if component.get("dim_case_embd"):
        raise ValueError(f"Set {path}.dim_case_embd to 0 when using {path}.moe.")
