# SPDX-License-Identifier: LGPL-3.0-or-later
"""Testing of energy models, including those carrying spin."""

from typing import (
    Any,
    NamedTuple,
)

import numpy as np

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.evaluation.metrics import (
    compute_energy_type_metrics,
    real_atom_mask,
    stress_scale,
    symmetrize_virial,
)
from deepmd.evaluation.reduction import (
    has_labels,
    label_frames,
)
from deepmd.infer.inputs import (
    evaluate_batch,
)
from deepmd.infer.model_test.base import (
    ChunkContext,
    ModelTester,
)

__all__ = ["EnerTester"]


def _write_energy_test_details(
    *,
    context: ChunkContext,
    atom_counts: np.ndarray,
    reference_energy: np.ndarray,
    prediction_energy: np.ndarray,
    reference_force: np.ndarray,
    prediction_force: np.ndarray,
    reference_virial: np.ndarray | None,
    prediction_virial: np.ndarray | None,
    out_put_spin: bool,
    symm_virial: bool = False,
    reference_stress: np.ndarray | None = None,
    prediction_stress: np.ndarray | None = None,
    reference_force_magnetic: np.ndarray | None = None,
    prediction_force_magnetic: np.ndarray | None = None,
    reference_hessian: np.ndarray | None = None,
    prediction_hessian: np.ndarray | None = None,
) -> None:
    """Write energy-type detail outputs after arrays have been aligned."""
    detail_path = context.detail_path
    assert detail_path is not None
    system = f"symm_v=1\n{context.system}" if symm_virial else context.system
    pe = np.concatenate(
        (
            np.reshape(reference_energy, [-1, 1]),
            np.reshape(prediction_energy, [-1, 1]),
        ),
        axis=1,
    )
    context.write_detail(
        detail_path.with_suffix(".e.out"),
        pe,
        header=f"{system}: data_e pred_e",
    )
    denominator = np.where(atom_counts > 0, atom_counts, np.nan)[:, None]
    pe_atom = pe / denominator
    context.write_detail(
        detail_path.with_suffix(".e_peratom.out"),
        pe_atom,
        header=f"{system}: data_e pred_e",
    )
    suffix = ".fr.out" if out_put_spin else ".f.out"
    context.write_detail(
        detail_path.with_suffix(suffix),
        np.concatenate(
            (reference_force.reshape(-1, 3), prediction_force.reshape(-1, 3)), axis=1
        ),
        header=f"{system}: data_fx data_fy data_fz pred_fx pred_fy pred_fz",
    )
    if out_put_spin:
        if (reference_force_magnetic is None) != (prediction_force_magnetic is None):
            raise ValueError(
                "Spin magnetic detail output requires both reference and prediction forces."
            )
        if (
            reference_force_magnetic is not None
            and prediction_force_magnetic is not None
        ):
            pf_mag = np.concatenate(
                (
                    np.reshape(reference_force_magnetic, [-1, 3]),
                    np.reshape(prediction_force_magnetic, [-1, 3]),
                ),
                axis=1,
            )
            context.write_detail(
                detail_path.with_suffix(".fm.out"),
                pf_mag,
                header=f"{system}: data_fmx data_fmy data_fmz pred_fmx pred_fmy pred_fmz",
            )
    if (reference_virial is None) != (prediction_virial is None):
        raise ValueError(
            "Virial detail output requires both reference and prediction virials."
        )
    if reference_virial is not None and prediction_virial is not None:
        pv = np.concatenate(
            (
                np.reshape(reference_virial, [-1, 9]),
                np.reshape(prediction_virial, [-1, 9]),
            ),
            axis=1,
        )
        context.write_detail(
            detail_path.with_suffix(".v.out"),
            pv,
            header=f"{system}: data_vxx data_vxy data_vxz data_vyx data_vyy "
            "data_vyz data_vzx data_vzy data_vzz pred_vxx pred_vxy pred_vxz pred_vyx "
            "pred_vyy pred_vyz pred_vzx pred_vzy pred_vzz",
        )
        pv_atom = pv / denominator
        context.write_detail(
            detail_path.with_suffix(".v_peratom.out"),
            pv_atom,
            header=f"{system}: data_vxx data_vxy data_vxz data_vyx data_vyy "
            "data_vyz data_vzx data_vzy data_vzz pred_vxx pred_vxy pred_vxz pred_vyx "
            "pred_vyy pred_vyz pred_vzx pred_vzy pred_vzz",
        )
    if (reference_stress is None) != (prediction_stress is None):
        raise ValueError(
            "Stress detail output requires both reference and prediction stresses."
        )
    if reference_stress is not None and prediction_stress is not None:
        ps = np.concatenate(
            (
                np.reshape(reference_stress, [-1, 9]),
                np.reshape(prediction_stress, [-1, 9]),
            ),
            axis=1,
        )
        context.write_detail(
            detail_path.with_suffix(".s.out"),
            ps,
            header=f"{system} (eV/Å³): data_sxx data_sxy data_sxz data_syx "
            "data_syy data_syz data_szx data_szy data_szz pred_sxx pred_sxy pred_sxz "
            "pred_syx pred_syy pred_syz pred_szx pred_szy pred_szz",
        )
    if reference_hessian is not None and prediction_hessian is not None:
        hessian_detail = np.concatenate(
            (
                reference_hessian.reshape(-1, 1),
                prediction_hessian.reshape(-1, 1),
            ),
            axis=1,
        )
        context.write_detail(
            detail_path.with_suffix(".h.out"),
            hessian_detail,
            header=f"{system}: data_h pred_h (3Na*3Na matrix in row-major order)",
        )


class _OptionalEnerOutputs(NamedTuple):
    """The optional trailing outputs of ``DeepPot.eval`` (``None`` when absent)."""

    atom_energy: "np.ndarray | None"
    atom_virial: "np.ndarray | None"
    force_mag: "np.ndarray | None"
    mask_mag: "np.ndarray | None"
    hessian: "np.ndarray | None"


def _split_optional_ener_outputs(
    ret: tuple,
    *,
    has_atom_ener: bool,
    has_spin: bool,
    has_hessian: bool,
    numb_test: int,
) -> _OptionalEnerOutputs:
    """Split the optional trailing outputs of ``DeepPot.eval``.

    ``DeepPot.eval`` appends its optional outputs after ``(energy, force,
    virial)`` in a fixed order: atomic ``(atom_energy, atom_virial)``, then spin
    ``(force_mag, mask_mag)``, then ``hessian``. Read them by advancing an index
    through the tuple in that same order, so the hessian slot is not confused
    with atomic energy/virial or spin outputs when those are also present.
    """
    atom_energy = atom_virial = force_mag = mask_mag = hessian = None
    idx = 3
    if has_atom_ener:
        atom_energy = ret[idx].reshape([numb_test, -1])
        atom_virial = ret[idx + 1].reshape([numb_test, -1])
        idx += 2
    if has_spin:
        force_mag = ret[idx].reshape([numb_test, -1])
        mask_mag = ret[idx + 1].reshape([numb_test, -1])
        idx += 2
    if has_hessian:
        hessian = ret[idx].reshape([numb_test, -1])
    return _OptionalEnerOutputs(atom_energy, atom_virial, force_mag, mask_mag, hessian)


class EnerTester(ModelTester):
    """Test an energy model against energies, forces and the virial."""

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

    def __init__(self, dp: Any, *, atomic: bool, symm_virial: bool = False) -> None:
        super().__init__(dp, atomic=atomic)
        self.symm_virial = symm_virial
        self.metric_keys = {
            "energy": ("mae_e", "rmse_e"),
            "energy_per_atom": ("mae_ea", "rmse_ea"),
            "virial": ("mae_v", "rmse_v"),
            "virial_per_atom": ("mae_va", "rmse_va"),
            "stress": ("mae_s", "rmse_s"),
            "atom_energy": self.per_system_only,
            "hessian": ("mae_h", "rmse_h"),
        }
        if dp.has_spin:
            self.metric_keys["force"] = ("mae_fr", "rmse_fr")
            self.metric_keys["force_magnetic"] = ("mae_fm", "rmse_fm")
        else:
            self.metric_keys["force"] = ("mae_f", "rmse_f")
            self.metric_keys["force_weighted"] = ("mae_fw", "rmse_fw")

    def add_data_requirements(self, data: DeepmdData) -> None:
        """Declare the labels an energy test consumes."""
        super().add_data_requirements(data)
        dp = self.dp
        data.add("energy", 1, atomic=False, must=False, high_prec=True)
        data.add("force", 3, atomic=True, must=False, high_prec=False)
        data.add("atom_pref", 1, atomic=True, must=False, high_prec=False, repeat=3)
        data.add("virial", 9, atomic=False, must=False, high_prec=False)
        if self.atomic:
            data.add("atom_ener", 1, atomic=True, must=True, high_prec=False)
        if dp.has_spin:
            data.add("spin", 3, atomic=True, must=True, high_prec=False)
            data.add("force_mag", 3, atomic=True, must=False, high_prec=False)
        if dp.supports_hessian:
            data.add("hessian", 1, atomic=False, must=False, special_shape="hessian")

    def evaluate_chunk(
        self,
        data: DeepmdData,
        test_data: dict,
        context: ChunkContext,
    ) -> dict[str, tuple[float, float]]:
        """Evaluate one chunk of an energy test."""
        dp = self.dp
        atype = test_data["type"]
        nframes, natoms = atype.shape
        spin = test_data["spin"].reshape([nframes, -1]) if dp.has_spin else None
        if "hessian" in test_data and "find_hessian" not in test_data:
            test_data = {**test_data, "find_hessian": dp.has_hessian}
        has_hessian = (
            "hessian" in test_data
            and bool(has_labels(label_frames(test_data, "hessian")))
            and (dp.has_hessian or dp.supports_hessian)
        )
        reports_virial = data.pbc and bool(
            has_labels(label_frames(test_data, "virial"))
        )
        request_virial = reports_virial or context.detail_path is not None
        ret = evaluate_batch(
            dp,
            data,
            test_data,
            atomic=self.atomic,
            spin=spin,
            hessian=has_hessian,
            _request_virial=request_virial,
        )
        energy = ret[0].reshape([nframes, 1])
        force = ret[1].reshape([nframes, -1])
        virial = ret[2].reshape([nframes, 9]) if request_virial else None
        if self.symm_virial and virial is not None:
            virial = symmetrize_virial(virial)
            test_data = dict(test_data)
            if "virial" in test_data:
                test_data["virial"] = symmetrize_virial(test_data["virial"])
        optional_outputs = _split_optional_ener_outputs(
            ret,
            has_atom_ener=self.atomic,
            has_spin=dp.has_spin,
            has_hessian=has_hessian,
            numb_test=nframes,
        )

        prediction = {"energy": energy, "force": force}
        if virial is not None:
            prediction["virial"] = virial
        if dp.has_spin:
            prediction["force_mag"] = optional_outputs.force_mag
            prediction["mask_mag"] = optional_outputs.mask_mag
        if has_hessian:
            prediction["hessian"] = optional_outputs.hessian
        if self.atomic:
            prediction["atom_energy"] = optional_outputs.atom_energy
        shared = compute_energy_type_metrics(
            prediction, test_data, natoms, data.pbc, extra_metrics=self.metric_keys
        )

        if context.detail_path is not None:
            real_atoms = real_atom_mask(atype, nframes, natoms)
            prediction_stress = reference_stress = None
            if reports_virial:
                scale = stress_scale(test_data["box"])
                prediction_stress = virial * scale
                reference_stress = test_data["virial"].reshape(-1, 9) * scale
            reference_magnetic = prediction_magnetic = None
            if dp.has_spin and has_labels(label_frames(test_data, "force_mag")):
                # Detail rows follow the original model layout, including padding.
                magnetic = optional_outputs.mask_mag.reshape(-1).astype(
                    bool, copy=False
                )
                reference_magnetic = test_data["force_mag"].reshape(-1, 3)[magnetic]
                prediction_magnetic = optional_outputs.force_mag.reshape(-1, 3)[
                    magnetic
                ]
            _write_energy_test_details(
                context=context,
                symm_virial=self.symm_virial,
                atom_counts=real_atoms.sum(axis=1),
                reference_energy=test_data["energy"],
                prediction_energy=energy,
                reference_force=test_data["force"],
                prediction_force=force,
                reference_virial=test_data["virial"],
                prediction_virial=virial,
                reference_stress=reference_stress,
                prediction_stress=prediction_stress,
                out_put_spin=dp.has_spin,
                reference_force_magnetic=reference_magnetic,
                prediction_force_magnetic=prediction_magnetic,
                reference_hessian=test_data["hessian"] if has_hessian else None,
                prediction_hessian=optional_outputs.hessian,
            )

        return shared.as_weighted_average_errors(self.metric_keys)
