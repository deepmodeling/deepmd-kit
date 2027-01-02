# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve the direct quantities and differentiable variables of a request."""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.composition.evaluation.computation import (
        Model,
    )


@dataclass(frozen=True, slots=True)
class Request:
    """Outputs, simultaneous features and the outer derivatives to preserve.

    Names in parameter_gradients select outputs whose gradients must reach
    the trainable parameters of this model. Feature names have a separate
    namespace. The permitted model behavior is independent of gradient use.
    A finite-difference step is in Å.
    """

    outputs: tuple[str, ...] = ()
    features: tuple[str, ...] = ()
    parameter_gradients: tuple[str, ...] = ()
    feature_gradients: tuple[str, ...] = ()
    hvp_method: Literal["exact", "finite_difference"] = "exact"
    step: float | None = None

    def __post_init__(self) -> None:
        if not self.outputs and not self.features:
            raise ValueError("Request at least one output or feature")
        for field in (
            "outputs",
            "features",
            "parameter_gradients",
            "feature_gradients",
        ):
            names = getattr(self, field)
            if (
                isinstance(names, str)
                or not all(isinstance(name, str) and name.strip() for name in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError(
                    f"Expected unique nonempty names in {field}, got {names!r}"
                )
            object.__setattr__(self, field, tuple(names))
        if not set(self.parameter_gradients).issubset(self.outputs):
            raise ValueError("Parameter gradients require the corresponding outputs")
        if not set(self.feature_gradients).issubset(self.features):
            raise ValueError("Feature gradients require the corresponding features")
        if self.hvp_method == "finite_difference":
            if self.step is None or not math.isfinite(self.step) or self.step <= 0:
                raise ValueError(
                    "Force differences require a finite positive step in Å"
                )
        elif self.hvp_method != "exact" or self.step is not None:
            raise ValueError(
                "Use exact HVP without a step or finite_difference with a step"
            )


@dataclass(frozen=True, slots=True)
class Requirements:
    """Names of direct and derived quantities used in one calculation."""

    direct_outputs: tuple[str, ...]
    source: str | None
    force: str | None
    force_mag: str | None
    virial: str | None
    atom_virial: str | None
    site: str | None
    hessian: str | None
    hvp: str | None
    center: bool


def requirements(model: Model, request: Request) -> Requirements:
    """Resolve declared derivatives before selecting a model's calculation."""
    for label, names, definitions in (
        ("output", request.outputs, model.output_specs),
        ("feature", request.features, model.feature_specs),
    ):
        for name in names:
            if name not in definitions:
                raise ValueError(f"Unknown {label} {name!r}")
    direct = {}
    derivatives = {}
    source = None
    site = None
    for name in request.outputs:
        derivative = model.responses.get(name)
        if derivative is None:
            direct[name] = None
            continue
        if source is not None and source != derivative.source:
            raise ValueError("Joint derivatives require a common source")
        source = derivative.source
        axes = model.output_specs[source].axes
        if axes and (
            axes != ("xyz",)
            or derivative.kind not in ("force", "virial", "atom_virial")
        ):
            raise ValueError(
                f"Unsupported source axes {axes} for {derivative.kind!r} of {source!r}"
            )
        if derivative.kind in derivatives:
            raise ValueError(f"Duplicate response {derivative.kind!r} of {source!r}")
        derivatives[derivative.kind] = name
        direct[source] = None
        if derivative.kind == "atom_virial":
            site = derivative.site
            if site not in model.output_specs:
                raise ValueError(f"Missing atomic decomposition for {source!r}")
            direct[site] = None
    hvp = derivatives.get("hvp")
    if request.step is not None and hvp is None:
        raise ValueError("A force-difference step requires a Hessian-vector product")
    return Requirements(
        tuple(direct),
        source,
        derivatives.get("force"),
        derivatives.get("force_mag"),
        derivatives.get("virial"),
        derivatives.get("atom_virial"),
        site,
        derivatives.get("hessian"),
        hvp,
        request.step is None or bool(request.features) or request.outputs != (hvp,),
    )
