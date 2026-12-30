# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select dataset labels and metrics from the fitted physical quantity."""

from __future__ import (
    annotations,
)

from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.output_def import (
    readout_names,
)
from deepmd.evaluation.energy import (
    EnergyTester,
)
from deepmd.evaluation.inputs import (
    evaluate_batch,
    model_conditions,
)
from deepmd.evaluation.property import (
    DensityTester,
    DosTester,
    PopulationTester,
    PropertyTester,
)
from deepmd.evaluation.tensor import (
    DipoleTester,
    PolarTester,
)

if TYPE_CHECKING:
    from deepmd.evaluation.dataset import (
        ModelTester,
    )
    from deepmd.infer import (
        DeepEval,
    )


def build_tester(
    model: DeepEval, *, atomic: bool, symm_virial: bool = False
) -> ModelTester:
    """Bind the selected head's prediction and conditions once per dataset pass.

    The physical kind selects the metrics independently of the fitted label.
    For example, a property named ``dipole`` retains its own component count
    and reduction, even when the dataset also contains tensor labels.
    """
    kind = model.output_kind
    if symm_virial and kind != "ener":
        raise ValueError("--symm-virial requires an energy or spin-energy model")

    conditions = model_conditions(model)
    inputs: dict[str, Any] = {
        "predict": partial(evaluate_batch, model.predict, conditions=conditions),
        "conditions": conditions,
        "atomic": atomic,
    }
    if kind == "ener":
        return EnergyTester(
            **inputs,
            has_spin=model.has_spin,
            has_hessian=model.has_hessian,
            supports_hessian=model.supports_hessian,
            symm_virial=symm_virial,
        )
    if kind == "density":
        return DensityTester(**inputs)
    if kind == "population":
        return PopulationTester(**inputs)

    field = model.output_def.def_outp.readout()
    if field is None:
        raise ValueError(f"Expected a reduced output for {kind!r}.")
    site, frame = readout_names(field.name, kind)
    if kind in ("dipole", "polar"):
        tensor = DipoleTester if kind == "dipole" else PolarTester
        return tensor(
            **inputs,
            label=f"atom_{field.name}" if atomic else field.name,
            output=site if atomic else frame,
            ndof=field.size,
            selected_types=model.get_sel_type() or None,
        )
    if kind in ("dos", "property"):
        vector = DosTester if kind == "dos" else PropertyTester
        return vector(**inputs, label=frame, atomic_label=site, width=field.size)
    raise ValueError(f"Testing is not supported for output kind {kind!r}.")
