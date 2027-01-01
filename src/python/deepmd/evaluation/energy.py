# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy and spin-energy predictions, label requirements and detail files."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.fields import (
    ENERGY_LABELS,
    MAGNETIC_FORCE_LABEL,
    DataRequirementItem,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
    ModelTester,
)
from deepmd.metrics.errors import (
    compute_energy_type_metrics,
    energy_outputs,
)
from deepmd.metrics.reduction import (
    has_labels,
    label_frames,
)

if TYPE_CHECKING:
    from deepmd.data.sources import (
        TestSystem,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
    )


@dataclass(frozen=True)
class _Quantity:
    """Metric names, display units and optional paired detail columns."""

    name: str
    token: str
    label: str
    unit: str
    detail: tuple[str, str, tuple[str, ...]] | None = None

    @property
    def keys(self) -> tuple[str, str]:
        return f"mae_{self.token}", f"rmse_{self.token}"


_SCALAR = ("",)
_CARTESIAN = ("x", "y", "z")
_MATRIX = tuple(i + j for i in _CARTESIAN for j in _CARTESIAN)
_ENERGIES = (
    _Quantity("energy", "e", "Energy {}", "eV", ("e", "e", _SCALAR)),
    _Quantity(
        "energy_per_atom", "ea", "Energy {}/Natoms", "eV", ("e_peratom", "e", _SCALAR)
    ),
)
_FORCES = (
    _Quantity("force", "f", "Force {}", "eV/Å", ("f", "f", _CARTESIAN)),
    _Quantity("force_weighted", "fw", "Weighted force {}", "eV/Å"),
)
_SPIN_FORCES = (
    _Quantity("force", "fr", "Real-space force {}", "eV/Å", ("fr", "f", _CARTESIAN)),
    _Quantity(
        "force_magnetic", "fm", "Magnetic force {}", "eV/μB", ("fm", "fm", _CARTESIAN)
    ),
)
_TENSORS = (
    _Quantity("virial", "v", "Virial {}", "eV", ("v", "v", _MATRIX)),
    _Quantity(
        "virial_per_atom", "va", "Virial {}/Natoms", "eV", ("v_peratom", "v", _MATRIX)
    ),
    _Quantity("stress", "s", "Stress {}", "eV/Å³", ("s", "s", _MATRIX)),
)
_ATOMIC_ENERGY = _Quantity("atom_energy", "ae", "Atomic energy {}", "eV")
_HESSIAN = _Quantity("hessian", "h", "Hessian {}", "eV/Å²", ("h", "h", _SCALAR))


@dataclass(kw_only=True)
class EnergyTester(ModelTester):
    """Compare energy and its requested derivatives in the input atom order."""

    atomic: bool = False
    has_spin: bool = False
    available_outputs: frozenset[str]
    symm_virial: bool = False

    per_system_only = _ATOMIC_ENERGY.keys

    def __post_init__(self) -> None:
        forces = _SPIN_FORCES if self.has_spin else _FORCES
        quantities = list(_ENERGIES)
        if "force" in self.available_outputs:
            quantities.extend(forces)
        if "virial" in self.available_outputs:
            quantities.extend(_TENSORS)
        if self.atomic:
            quantities.append(_ATOMIC_ENERGY)
        if "hessian" in self.available_outputs:
            quantities.append(_HESSIAN)
        self.metric_keys = {q.name: q.keys for q in quantities}
        self.quantities = {q.name: q for q in quantities}
        self.report = tuple(
            (key, q.label.format(kind), q.unit)
            for q in quantities
            for key, kind in zip(q.keys, ("MAE", "RMSE"), strict=True)
        )

    def label_requirements(self) -> list[DataRequirementItem]:
        fields = list(ENERGY_LABELS)
        if self.atomic:
            fields.append(DataRequirementItem("atom_ener", 1, atomic=True, must=True))
        if self.has_spin:
            fields.append(MAGNETIC_FORCE_LABEL)
        else:
            fields.append(DataRequirementItem("atom_pref", 1, atomic=True, repeat=3))
        if "hessian" in self.available_outputs:
            fields.append(DataRequirementItem("hessian", 1))
        return fields

    def evaluate_chunk(
        self,
        data: TestSystem,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, MetricTotal]:
        """Request one named prediction for metrics and optional detail files."""
        details = context.detail_path is not None
        fields = energy_outputs(test_data, has_pbc=data.pbc, has_spin=self.has_spin)
        if details:
            # Labeled quantities must be computable. Other predictions are
            # included only when the model provides them.
            extra = {"energy", "force", "virial"}
            if self.has_spin:
                extra.update(("force_mag", "mask_mag"))
            fields.update(extra & self.available_outputs)
        if self.atomic:
            fields.update(("atom_energy", "mask"))
        if "hessian" in self.available_outputs and has_labels(
            label_frames(test_data, "hessian")
        ):
            fields.add("hessian")
        if not fields:
            return {}
        prediction = self.predict_batch(data, test_data, output=tuple(sorted(fields)))

        return compute_energy_type_metrics(
            prediction,
            test_data,
            data.pbc,
            metric_keys=self.metric_keys,
            symm_virial=self.symm_virial,
            detail=partial(self._write_detail, context) if details else None,
        )

    def _write_detail(
        self,
        context: ChunkContext,
        name: str,
        ref: np.ndarray,
        pred: np.ndarray,
        selected: np.ndarray,
        magnetic: np.ndarray | None,
    ) -> None:
        """Write paired columns in input order, leaving absent labels as NaNs."""
        quantity = self.quantities[name]
        if quantity.detail is None:
            return
        suffix, field, components = quantity.detail
        # Preserve every force slot in the input order. Magnetic forces
        # use the model's magnetic sites, independently of label presence.
        if not selected.all():
            valid = selected.reshape((-1,) + (1,) * (ref.ndim - 1))
            ref = np.where(valid, ref, np.nan)
        if magnetic is not None:
            ref, pred = ref[magnetic], pred[magnetic]
        width = len(components)
        columns = " ".join(
            f"{source}_{field}{axis}"
            for source in ("data", "pred")
            for axis in components
        )
        system = context.system
        if self.symm_virial:
            system = f"symm_v=1\n{system}"
        if name == "stress":
            system += f" ({quantity.unit})"
        if name == "hessian":
            columns += " (3Na*3Na matrix in row-major order)"
        context.write_detail(
            context.path(f".{suffix}.out", grouped=False),
            np.column_stack((ref.reshape(-1, width), pred.reshape(-1, width))),
            header=f"{system}: {columns}",
        )
