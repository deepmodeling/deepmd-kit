# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select dataset labels and metrics from the fitted physical quantity."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    nullcontext,
)
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.evaluation.dataset import (
    DatasetEvaluation,
    EvaluationMetric,
    SourceEvaluation,
)
from deepmd.evaluation.energy import (
    EnergyTester,
)
from deepmd.evaluation.inputs import (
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
    from collections.abc import (
        Iterable,
    )
    from os import (
        PathLike,
    )

    import torch

    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.evaluation.dataset import (
        DetailFiles,
        EvaluationSource,
        ModelTester,
    )
    from deepmd.infer import (
        DeepEval,
    )
    from deepmd.infer.session import (
        ModelInput,
    )

__all__ = [
    "DatasetEvaluation",
    "EvaluationMetric",
    "SourceEvaluation",
    "build_tester",
    "evaluate_dataset",
]


log = logging.getLogger(__name__)


def _readout_name(model: DeepEval) -> str:
    kind = model.output_kind
    if kind == "ener":
        return "energy"
    if kind in ("density", "population"):
        return kind
    readout = model.output_def.readout(kind)
    if readout is None:
        raise ValueError(f"Expected a reduced output for {kind!r}.")
    return readout.field.name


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

    inputs: dict[str, Any] = {
        "predict": model.predict,
        "conditions": model_conditions(model),
    }
    if kind == "ener":
        return EnergyTester(
            **inputs,
            atomic=atomic,
            has_spin=model.has_spin,
            available_outputs=model.available_outputs,
            symm_virial=symm_virial,
        )
    if kind == "density":
        return DensityTester(**inputs)
    if kind == "population":
        return PopulationTester(**inputs)

    readout = model.output_def.readout(kind)
    if readout is None:
        raise ValueError(f"Expected a reduced output for {kind!r}.")
    field, site, frame = readout
    if kind in ("dipole", "polar"):
        tensor = DipoleTester if kind == "dipole" else PolarTester
        return tensor(
            **inputs,
            atomic=atomic,
            label=f"atom_{field.name}" if atomic else field.name,
            output=site if atomic else frame,
            ndof=field.size,
            selected_types=model.get_sel_type() or None,
            available_outputs=model.available_outputs,
        )
    if kind in ("dos", "property"):
        vector = DosTester if kind == "dos" else PropertyTester
        return vector(
            **inputs,
            atomic=atomic,
            label=frame,
            atomic_label=site,
            width=field.size,
        )
    raise ValueError(f"Testing is not supported for output kind {kind!r}.")


def evaluate_dataset(
    model: DeepEval | ModelInput,
    systems: EvaluationSource | Iterable[EvaluationSource],
    *,
    head: CheckpointHead = None,
    atomic: bool = False,
    symm_virial: bool = False,
    shuffle_test: bool = False,
    numb_test: int = 0,
    detail_file: str | PathLike[str] | DetailFiles | None = None,
    device: str | torch.device | None = None,
) -> DatasetEvaluation:
    """Evaluate one selected model head across one or more labeled sources.

    Parameters
    ----------
    model : DeepEval or ModelInput
        An open evaluator, model path, live model or serialized model record.
    systems : str, PathLike, TestSystem or iterable thereof
        One or more NumPy, HDF5, LMDB or open test data sources. Open
        readers retain their selected frame order and element indices.
        Pass a path to shuffle frames or remap elements.
    head : CheckpointHead, optional
        Checkpoint task name, alias or ``0`` when loading a model path.
    atomic : bool, default: False
        Evaluate per-atom labels when supported by the selected head.
    symm_virial : bool, default: False
        Compare the symmetric parts of virial and stress tensors.
    shuffle_test : bool, default: False
        Shuffle frames before applying ``numb_test``.
    numb_test : int, default: 0
        Maximum frames per system, or per atom count in an LMDB dataset.
        Zero evaluates all frames.
    detail_file : str, PathLike or DetailFiles, optional
        Prefix for reference/prediction details, optionally accompanied by
        other files that the evaluation must preserve.
    device : str or torch.device, optional
        Execution device when loading a PyTorch model.

    Returns
    -------
    DatasetEvaluation
        Pooled and per-source metrics with effective denominators, display
        units and the selected head identity.

    Raises
    ------
    ValueError
        If ``head`` or ``device`` is provided alongside an already open
        :class:`~deepmd.infer.DeepEval`.
    """
    from deepmd.infer import (
        DeepEval,
    )

    if isinstance(model, DeepEval):
        if head is not None or device is not None:
            raise ValueError(
                "Specify head and device when loading a model, not on an open DeepEval."
            )
        context = nullcontext(model)
    else:
        context = DeepEval(model, head=head, device=device)
    with context as evaluator:
        tester = build_tester(evaluator, atomic=atomic, symm_virial=symm_virial)
        if symm_virial:
            log.info("Comparing the symmetric parts of the virial and stress tensors.")
        result = tester.evaluate(
            systems,
            type_map=evaluator.get_type_map(),
            shuffle_test=shuffle_test,
            numb_test=numb_test,
            detail_file=detail_file,
            uniform_charge_spin=evaluator.requires_uniform_charge_spin,
            hessian_output=evaluator.has_hessian,
            model_input=evaluator.session.source_file or evaluator.model_path,
        )
        return replace(
            result,
            model=evaluator.model_path,
            head=evaluator.head,
            output_kind=evaluator.output_kind,
            readout=_readout_name(evaluator),
        )
