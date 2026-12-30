# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy and spin-energy predictions, label requirements and detail files."""

from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.array.reader import (
    DeepmdData,
)
from deepmd.evaluation.dataset import (
    ChunkContext,
    ModelTester,
)
from deepmd.evaluation.metrics import (
    compute_energy_type_metrics,
    energy_outputs,
)
from deepmd.evaluation.reduction import (
    has_labels,
    label_frames,
)


@dataclass(kw_only=True)
class EnergyTester(ModelTester):
    """Compare energy and its requested derivatives in the input atom order."""

    has_spin: bool = False
    supports_hessian: bool = False
    symm_virial: bool = False

    report = (
        ("mae_e", "Energy MAE         : {} eV"),
        ("rmse_e", "Energy RMSE        : {} eV"),
        ("mae_ea", "Energy MAE/Natoms  : {} eV"),
        ("rmse_ea", "Energy RMSE/Natoms : {} eV"),
        ("mae_f", "Force  MAE         : {} eV/Å"),
        ("rmse_f", "Force  RMSE        : {} eV/Å"),
        ("mae_fw", "Force weighted MAE : {} eV/Å"),
        ("rmse_fw", "Force weighted RMSE: {} eV/Å"),
        ("mae_fr", "Force atom MAE      : {} eV/Å"),
        ("rmse_fr", "Force atom RMSE     : {} eV/Å"),
        ("mae_fm", "Force spin MAE      : {} eV/uB"),
        ("rmse_fm", "Force spin RMSE     : {} eV/uB"),
        ("mae_v", "Virial MAE         : {} eV"),
        ("rmse_v", "Virial RMSE        : {} eV"),
        ("mae_va", "Virial MAE/Natoms  : {} eV"),
        ("rmse_va", "Virial RMSE/Natoms : {} eV"),
        ("mae_s", "Stress MAE         : {} eV/Å³"),
        ("rmse_s", "Stress RMSE        : {} eV/Å³"),
        ("mae_ae", "Atomic ener MAE    : {} eV"),
        ("rmse_ae", "Atomic ener RMSE   : {} eV"),
        ("mae_h", "Hessian MAE        : {} eV/Å^2"),
        ("rmse_h", "Hessian RMSE       : {} eV/Å^2"),
    )
    per_system_only = ("mae_ae", "rmse_ae")

    def __post_init__(self) -> None:
        self.metric_keys = {
            "energy": ("mae_e", "rmse_e"),
            "energy_per_atom": ("mae_ea", "rmse_ea"),
            "virial": ("mae_v", "rmse_v"),
            "virial_per_atom": ("mae_va", "rmse_va"),
            "stress": ("mae_s", "rmse_s"),
            "hessian": ("mae_h", "rmse_h"),
        }
        if self.atomic:
            self.metric_keys["atom_energy"] = self.per_system_only
        if self.has_spin:
            self.metric_keys["force"] = ("mae_fr", "rmse_fr")
            self.metric_keys["force_magnetic"] = ("mae_fm", "rmse_fm")
        else:
            self.metric_keys["force"] = ("mae_f", "rmse_f")
            self.metric_keys["force_weighted"] = ("mae_fw", "rmse_fw")

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare only the labels consumed by this test."""
        super().add_data_requirements(data)
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        data.add("force", 3, atomic=True, must=False, high_prec=False)
        data.add("virial", 9, atomic=False, must=False, high_prec=False)
        if self.atomic:
            data.add("atom_ener", 1, atomic=True, must=True, high_prec=False)
        if self.has_spin:
            data.add("force_mag", 3, atomic=True, must=False, high_prec=False)
        else:
            data.add("atom_pref", 1, atomic=True, must=False, high_prec=False, repeat=3)
        if self.supports_hessian:
            data.add("hessian", 1, atomic=False, must=False, special_shape="hessian")

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict[str, Any],
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Request one named prediction for metrics and optional detail files."""
        nframes, natoms = test_data["type"].shape
        details = context.detail_file is not None
        if details:
            fields = {"energy", "force", "virial"}
            if self.has_spin:
                fields.update(("force_mag", "mask_mag"))
        else:
            fields = energy_outputs(test_data, has_pbc=data.pbc, has_spin=self.has_spin)
        if self.atomic:
            fields.add("atom_energy")
        if self.supports_hessian and has_labels(label_frames(test_data, "hessian")):
            fields.add("hessian")
        if not fields:
            return {}
        prediction = self.predict(data, test_data, output=tuple(sorted(fields)))

        def write(name: str, ref: np.ndarray, pred: np.ndarray) -> None:
            if name == "force_magnetic":
                magnetic = prediction["mask_mag"].reshape(nframes, natoms).astype(bool)
                ref, pred = ref[magnetic], pred[magnetic]
            if name == "force" and self.has_spin:
                name = "force_real"
            _write_detail(context, name, ref, pred, self.symm_virial)

        return compute_energy_type_metrics(
            prediction,
            test_data,
            natoms,
            data.pbc,
            metric_keys=self.metric_keys,
            symm_virial=self.symm_virial,
            detail=write if details else None,
        )


_CARTESIAN = ("x", "y", "z")
_MATRIX = tuple(i + j for i in _CARTESIAN for j in _CARTESIAN)
_COLUMNS = {
    "energy": ("e", "e", ("",)),
    "energy_per_atom": ("e_peratom", "e", ("",)),
    "force": ("f", "f", _CARTESIAN),
    "force_real": ("fr", "f", _CARTESIAN),
    "force_magnetic": ("fm", "fm", _CARTESIAN),
    "virial": ("v", "v", _MATRIX),
    "virial_per_atom": ("v_peratom", "v", _MATRIX),
    "stress": ("s", "s", _MATRIX),
    "hessian": ("h", "h", ("",)),
}


def _write_detail(
    context: ChunkContext,
    name: str,
    reference: np.ndarray,
    prediction: np.ndarray,
    symm_virial: bool,
) -> None:
    """Write paired reference and prediction columns without re-evaluating errors."""
    if name not in _COLUMNS:
        return
    suffix, field, components = _COLUMNS[name]
    path = context.detail_path
    assert path is not None
    width = len(components)
    columns = " ".join(
        f"{source}_{field}{axis}" for source in ("data", "pred") for axis in components
    )
    system = f"symm_v=1\n{context.system}" if symm_virial else context.system
    if name == "stress":
        system += " (eV/Å³)"
    if name == "hessian":
        columns += " (3Na*3Na matrix in row-major order)"
    context.write_detail(
        path.with_suffix(f".{suffix}.out"),
        np.column_stack((reference.reshape(-1, width), prediction.reshape(-1, width))),
        header=f"{system}: {columns}",
    )
