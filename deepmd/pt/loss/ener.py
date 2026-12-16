# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch
import torch.nn.functional as F

from deepmd.dpmodel.loss.reduction import (
    masked_atom_mean,
    masked_pair_mean,
    per_frame_component_mean,
)
from deepmd.pt.loss.loss import (
    TaskLoss,
)
from deepmd.pt.utils import (
    env,
)
from deepmd.pt.utils.env import (
    GLOBAL_PT_FLOAT_PRECISION,
)
from deepmd.utils.data import (
    DataRequirementItem,
)
from deepmd.utils.loss import (
    resolve_huber_deltas,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


def _huber_from_residual(residual: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    abs_error = torch.abs(residual)
    quadratic_loss = 0.5 * torch.pow(residual, 2)
    linear_loss = delta * (abs_error - 0.5 * delta)
    loss = torch.where(abs_error <= delta, quadratic_loss, linear_loss)
    return torch.mean(loss)


def custom_huber_loss(
    predictions: torch.Tensor, targets: torch.Tensor, delta: float = 1.0
) -> torch.Tensor:
    return _huber_from_residual(targets - predictions, delta)


class EnergyStdLoss(TaskLoss):
    def __init__(
        self,
        starter_learning_rate: float = 1.0,
        start_pref_e: float = 0.0,
        limit_pref_e: float = 0.0,
        start_pref_f: float = 0.0,
        limit_pref_f: float = 0.0,
        start_pref_v: float = 0.0,
        limit_pref_v: float = 0.0,
        start_pref_ae: float = 0.0,
        limit_pref_ae: float = 0.0,
        start_pref_pf: float = 0.0,
        limit_pref_pf: float = 0.0,
        relative_f: float | None = None,
        enable_atom_ener_coeff: bool = False,
        start_pref_gf: float = 0.0,
        limit_pref_gf: float = 0.0,
        numb_generalized_coord: int = 0,
        start_pref_h: float = 0.0,
        limit_pref_h: float = 0.0,
        loss_func: str = "mse",
        inference: bool = False,
        use_huber: bool = False,
        use_default_pf: bool = False,
        f_use_norm: bool = False,
        huber_delta: float | list[float] = 0.01,
        intensive_ener_virial: bool = False,
        start_pref_se: float = 0.0,
        limit_pref_se: float = 0.0,
        start_pref_ts: float = 0.0,
        limit_pref_ts: float = 0.0,
        relative_ts: float | None = None,
        **kwargs: Any,
    ) -> None:
        r"""Construct a layer to compute loss on energy, force and virial.

        Parameters
        ----------
        starter_learning_rate : float
            The learning rate at the start of the training.
        start_pref_e : float
            The prefactor of energy loss at the start of the training.
        limit_pref_e : float
            The prefactor of energy loss at the end of the training.
        start_pref_f : float
            The prefactor of force loss at the start of the training.
        limit_pref_f : float
            The prefactor of force loss at the end of the training.
        start_pref_v : float
            The prefactor of virial loss at the start of the training.
        limit_pref_v : float
            The prefactor of virial loss at the end of the training.
        start_pref_ae : float
            The prefactor of atomic energy loss at the start of the training.
        limit_pref_ae : float
            The prefactor of atomic energy loss at the end of the training.
        start_pref_pf : float
            The prefactor of atomic prefactor force loss at the start of the training.
        limit_pref_pf : float
            The prefactor of atomic prefactor force loss at the end of the training.
        relative_f : float
            If provided, relative force error will be used in the loss. The difference
            of force will be normalized by the magnitude of the force in the label with
            a shift given by relative_f
        enable_atom_ener_coeff : bool
            if true, the energy will be computed as \sum_i c_i E_i
        start_pref_gf : float
            The prefactor of generalized force loss at the start of the training.
        limit_pref_gf : float
            The prefactor of generalized force loss at the end of the training.
        numb_generalized_coord : int
            The dimension of generalized coordinates.
        start_pref_h : float
            The prefactor of Hessian loss at the start of the training.
        limit_pref_h : float
            The prefactor of Hessian loss at the end of the training.
        loss_func : str
            Loss function type. Options: 'mse' (Mean Squared Error, L2 loss, default) or 'mae' (Mean Absolute Error, L1 loss).
            MAE loss is less sensitive to outliers compared to MSE loss.
        inference : bool
            If true, it will output all losses found in output, ignoring the pre-factors.
        use_default_pf : bool
            If true, use default atom_pref of 1.0 for all atoms when atom_pref data is not provided.
            This allows using the prefactor force loss (pf) without requiring atom_pref.npy files.
        use_huber : bool
            Enables Huber loss calculation for energy/force/virial terms with user-defined threshold delta (D).
            The loss function smoothly transitions between L2 and L1 loss:
            - For absolute prediction errors within D: quadratic loss (0.5 * (error**2))
            - For absolute errors exceeding D: linear loss (D * |error| - 0.5 * D)
            Formula: loss = 0.5 * (error**2) if |error| <= D else D * (|error| - 0.5 * D).
        f_use_norm : bool
            If true, use L2 norm of force vectors for loss calculation when loss_func='mae' or use_huber is True.
            Instead of computing loss on force components, computes loss on ||F_pred - F_label||_2.
            This treats the force vector as a whole rather than three independent components.
        huber_delta : float | list[float]
            The threshold delta (D) used for Huber loss, controlling transition between
            L2 and L1 loss. It can be either one float shared by all terms or a list of
            three values ordered as [energy, force, virial].
        intensive_ener_virial : bool
            Controls size normalization for energy and virial loss terms. For the non-Huber
            MSE path, setting this to true applies 1/N^2 scaling, while false uses the legacy
            1/N scaling. For MAE, the normalization remains 1/N. For Huber loss, residuals are
            first normalized by 1/N before applying the Huber formula, so this option does not
            provide a pure 1/N versus 1/N^2 toggle in that path. The default is false for
            backward compatibility with models trained using deepmd-kit <= 3.1.3.
        start_pref_se : float
            The prefactor of electronic entropy loss at the start of the training.
        limit_pref_se : float
            The prefactor of electronic entropy loss at the end of the training.
        start_pref_ts : float
            The prefactor of entropy contribution (T*S) loss at the start of the training.
        limit_pref_ts : float
            The prefactor of entropy contribution (T*S) loss at the end of the training.
        relative_ts : float
            If provided, relative error will be used for the T*S loss. The difference
            of T*S will be normalized by the magnitude of the T*S label with a shift
            given by relative_ts, i.e. D(TS) / ( |TS| + relative_ts ). This helps
            balance the loss contribution across wide temperature ranges where T*S
            spans multiple orders of magnitude.
        **kwargs
            Other keyword arguments.
        """
        super().__init__()

        # Validate loss_func
        valid_loss_funcs = ["mse", "mae"]
        if loss_func not in valid_loss_funcs:
            raise ValueError(
                f"Invalid loss_func '{loss_func}'. Must be one of {valid_loss_funcs}."
            )

        self.loss_func = loss_func
        self.starter_learning_rate = starter_learning_rate
        self.has_e = (start_pref_e != 0.0 and limit_pref_e != 0.0) or inference
        self.has_f = (start_pref_f != 0.0 and limit_pref_f != 0.0) or inference
        self.has_v = (start_pref_v != 0.0 and limit_pref_v != 0.0) or inference
        self.has_ae = (start_pref_ae != 0.0 and limit_pref_ae != 0.0) or inference
        self.has_pf = (start_pref_pf != 0.0 and limit_pref_pf != 0.0) or inference
        self.has_gf = start_pref_gf != 0.0 and limit_pref_gf != 0.0
        # Hessian labels scale quadratically with the atom count. Unlike the
        # linear-size labels above, do not request them merely because a mock
        # inference loss is collecting requirements for ``dp change-bias``.
        self.has_h = start_pref_h != 0.0 or limit_pref_h != 0.0
        self.has_se = start_pref_se != 0.0 or limit_pref_se != 0.0
        self.has_ts = start_pref_ts != 0.0 or limit_pref_ts != 0.0

        self.start_pref_e = start_pref_e
        self.limit_pref_e = limit_pref_e
        self.start_pref_f = start_pref_f
        self.limit_pref_f = limit_pref_f
        self.start_pref_v = start_pref_v
        self.limit_pref_v = limit_pref_v
        self.start_pref_ae = start_pref_ae
        self.limit_pref_ae = limit_pref_ae
        self.start_pref_pf = start_pref_pf
        self.limit_pref_pf = limit_pref_pf
        self.start_pref_gf = start_pref_gf
        self.limit_pref_gf = limit_pref_gf
        self.start_pref_h = start_pref_h
        self.limit_pref_h = limit_pref_h
        self.start_pref_se = start_pref_se
        self.limit_pref_se = limit_pref_se
        self.start_pref_ts = start_pref_ts
        self.limit_pref_ts = limit_pref_ts
        self.use_default_pf = use_default_pf
        self.relative_f = relative_f
        self.relative_ts = relative_ts
        if relative_ts is not None and relative_ts <= 0.0:
            raise ValueError("relative_ts must be positive.")
        self.enable_atom_ener_coeff = enable_atom_ener_coeff
        self.numb_generalized_coord = numb_generalized_coord
        if self.has_gf and self.numb_generalized_coord < 1:
            raise RuntimeError(
                "When generalized force loss is used, the dimension of generalized coordinates should be larger than 0"
            )
        self.inference = inference
        self.use_huber = use_huber
        self.f_use_norm = f_use_norm
        self.intensive_ener_virial = intensive_ener_virial
        if self.f_use_norm and not (self.use_huber or self.loss_func == "mae"):
            raise RuntimeError(
                "f_use_norm can only be True when use_huber or loss_func='mae'."
            )
        self.huber_delta = huber_delta
        (
            self._huber_delta_energy,
            self._huber_delta_force,
            self._huber_delta_virial,
        ) = resolve_huber_deltas(huber_delta)
        if self.use_huber and (
            self.has_pf or self.has_gf or self.relative_f is not None
        ):
            raise RuntimeError(
                "Huber loss is not implemented for force with atom_pref, generalized force and relative force."
            )
        if self.use_huber and self.has_h:
            raise RuntimeError("Huber loss is not implemented for hessian.")

    def forward(
        self,
        input_dict: dict[str, torch.Tensor],
        model: torch.nn.Module,
        label: dict[str, torch.Tensor],
        natoms: int,
        learning_rate: float,
        mae: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        """Return loss on energy and force.

        Parameters
        ----------
        input_dict : dict[str, torch.Tensor]
            Model inputs.
        model : torch.nn.Module
            Model to be used to output the predictions.
        label : dict[str, torch.Tensor]
            Labels.
        natoms : int
            The local atom number.

        Returns
        -------
        model_pred: dict[str, torch.Tensor]
            Model predictions.
        loss: torch.Tensor
            Loss for model to minimize.
        more_loss: dict[str, torch.Tensor]
            Other losses for display.
        """
        entropy_enabled = self.has_se or self.has_ts
        find_entropy = (
            label.get("find_ele_entropy", 0.0) if "ele_entropy" in label else 0.0
        )
        entropy_supervised = entropy_enabled and find_entropy != 0.0
        fparam = input_dict.get("fparam")
        if entropy_supervised and fparam is None:
            raise ValueError(
                "Entropy fitting requires electronic temperatures in fparam."
            )
        if entropy_supervised and natoms == 0:
            raise ValueError(
                "Entropy fitting requires at least one real atom per frame."
            )

        model_pred = self._inject_atom_mask(model(**input_dict), input_dict)
        coef = learning_rate / self.starter_learning_rate
        pref_e = self.limit_pref_e + (self.start_pref_e - self.limit_pref_e) * coef
        pref_f = self.limit_pref_f + (self.start_pref_f - self.limit_pref_f) * coef
        pref_v = self.limit_pref_v + (self.start_pref_v - self.limit_pref_v) * coef
        pref_ae = self.limit_pref_ae + (self.start_pref_ae - self.limit_pref_ae) * coef
        pref_pf = self.limit_pref_pf + (self.start_pref_pf - self.limit_pref_pf) * coef
        pref_gf = self.limit_pref_gf + (self.start_pref_gf - self.limit_pref_gf) * coef
        pref_h = self.limit_pref_h + (self.start_pref_h - self.limit_pref_h) * coef
        pref_se = self.limit_pref_se + (self.start_pref_se - self.limit_pref_se) * coef
        pref_ts = self.limit_pref_ts + (self.start_pref_ts - self.limit_pref_ts) * coef

        loss = torch.zeros(1, dtype=env.GLOBAL_PT_FLOAT_PRECISION, device=env.DEVICE)[0]
        more_loss = {}
        # more_loss['log_keys'] = []  # showed when validation on the fly
        # more_loss['test_keys'] = []  # showed when doing dp test
        atom_norm = 1.0 / natoms

        # Per-frame mask: recover real-atom count per frame when mask is provided.
        if "mask" in model_pred:
            maskf = model_pred["mask"]  # [nf, nloc], float
            real_natoms_f = torch.sum(maskf, dim=-1)  # [nf]
            if entropy_supervised and torch.any(real_natoms_f == 0):
                raise ValueError(
                    "Entropy fitting requires at least one real atom per frame."
                )
            inv = (1.0 / real_natoms_f).reshape(-1)  # [nf]
            _nf = maskf.shape[0]
            _nloc = maskf.shape[1]
        else:
            # inv, _nf, _nloc are only read inside ``if maskf is not None`` guards,
            # so leaving them unset here is safe (and avoids dead-store warnings).
            maskf = None
        # Normalization exponent controls loss scaling with system size:
        # - norm_exp=2 (intensive_ener_virial=True): loss uses 1/N² scaling, making it independent of system size
        # - norm_exp=1 (intensive_ener_virial=False, legacy): loss uses 1/N scaling, which varies with system size
        norm_exp = 2 if self.intensive_ener_virial else 1
        if self.has_e and "energy" in model_pred and "energy" in label:
            energy_pred = model_pred["energy"]
            energy_label = label["energy"]
            if self.enable_atom_ener_coeff and "atom_energy" in model_pred:
                atom_ener_pred = model_pred["atom_energy"]
                # when ener_coeff (\nu) is defined, the energy is defined as
                # E = \sum_i \nu_i E_i
                # instead of the sum of atomic energies.
                #
                # A case is that we want to train reaction energy
                # A + B -> C + D
                # E = - E(A) - E(B) + E(C) + E(D)
                # A, B, C, D could be put far away from each other
                atom_ener_coeff = label["atom_ener_coeff"]
                atom_ener_coeff = atom_ener_coeff.reshape(atom_ener_pred.shape)
                energy_pred = torch.sum(atom_ener_coeff * atom_ener_pred, dim=1)
            find_energy = label.get("find_energy", 0.0)
            pref_e = pref_e * find_energy
            if self.loss_func == "mse":
                l2_ener_loss = torch.mean(torch.square(energy_pred - energy_label))
                if not self.inference:
                    more_loss["l2_ener_loss"] = self.display_if_exist(
                        l2_ener_loss.detach(), find_energy
                    )
                if maskf is not None:
                    # Idiom 2 (extensive): per-frame normalization.
                    se = torch.square(energy_pred - energy_label)  # [nf, k]
                    per_frame = per_frame_component_mean(se)  # [nf]
                    if not self.use_huber:
                        loss += pref_e * torch.mean(per_frame * inv**norm_exp)
                    else:
                        inv_col = inv.reshape(_nf, 1)
                        l_huber_loss = custom_huber_loss(
                            inv_col * energy_pred,
                            inv_col * energy_label,
                            delta=self._huber_delta_energy,
                        )
                        loss += pref_e * l_huber_loss
                    rmse_e = torch.sqrt(torch.mean(per_frame * inv**2))
                    more_loss["rmse_e"] = self.display_if_exist(
                        rmse_e.detach(), find_energy
                    )
                else:
                    if not self.use_huber:
                        loss += atom_norm**norm_exp * (pref_e * l2_ener_loss)
                    else:
                        l_huber_loss = custom_huber_loss(
                            atom_norm * energy_pred,
                            atom_norm * energy_label,
                            delta=self._huber_delta_energy,
                        )
                        loss += pref_e * l_huber_loss
                    rmse_e = l2_ener_loss.sqrt() * atom_norm
                    more_loss["rmse_e"] = self.display_if_exist(
                        rmse_e.detach(), find_energy
                    )
                # more_loss['log_keys'].append('rmse_e')
            elif self.loss_func == "mae":
                l1_ener_loss = F.l1_loss(
                    energy_pred.reshape(-1),
                    energy_label.reshape(-1),
                    reduction="mean",
                )
                if maskf is not None:
                    per_frame_ae = per_frame_component_mean(
                        torch.abs(energy_pred - energy_label)
                    )
                    l1_ener_masked = torch.mean(per_frame_ae * inv)
                    loss += pref_e * l1_ener_masked
                    more_loss["mae_e"] = self.display_if_exist(
                        l1_ener_masked.detach(), find_energy
                    )
                else:
                    loss += atom_norm * (pref_e * l1_ener_loss)
                    more_loss["mae_e"] = self.display_if_exist(
                        l1_ener_loss.detach() * atom_norm,
                        find_energy,
                    )
                # more_loss['log_keys'].append('rmse_e')
            else:
                raise NotImplementedError(
                    f"Loss type {self.loss_func} is not implemented for energy loss."
                )
            if mae:
                if maskf is not None:
                    per_frame_ae = per_frame_component_mean(
                        torch.abs(energy_pred - energy_label)
                    )
                    mae_e = torch.mean(per_frame_ae * inv)
                else:
                    mae_e = (
                        torch.mean(torch.abs(energy_pred - energy_label)) * atom_norm
                    )
                more_loss["mae_e"] = self.display_if_exist(mae_e.detach(), find_energy)
                mae_e_all = torch.mean(torch.abs(energy_pred - energy_label))
                more_loss["mae_e_all"] = self.display_if_exist(
                    mae_e_all.detach(), find_energy
                )

        if (
            (self.has_f or self.has_pf or self.relative_f or self.has_gf)
            and "force" in model_pred
            and "force" in label
        ):
            find_force = label.get("find_force", 0.0)
            pref_f = pref_f * find_force
            force_pred = model_pred["force"]
            force_label = label["force"]
            diff_f = (force_label - force_pred).reshape(-1)

            if self.relative_f is not None:
                force_label_3 = force_label.reshape(-1, 3)
                norm_f = force_label_3.norm(dim=1, keepdim=True) + self.relative_f
                diff_f_3 = diff_f.reshape(-1, 3)
                diff_f_3 = diff_f_3 / norm_f
                diff_f = diff_f_3.reshape(-1)

            if self.has_f:
                if self.loss_func == "mse":
                    l2_force_loss = torch.mean(torch.square(diff_f))
                    if not self.inference:
                        more_loss["l2_force_loss"] = self.display_if_exist(
                            l2_force_loss.detach(), find_force
                        )
                    if maskf is not None:
                        # Idiom 1 (per-atom masked mean, ncomp=3).
                        diff_f_3d = diff_f.reshape(_nf, _nloc, 3)
                        # Masked MSE computed for rmse_f display regardless of use_huber.
                        l2_f_masked = masked_atom_mean(
                            torch.square(diff_f_3d), maskf, 3
                        )
                        if not self.use_huber:
                            loss += (pref_f * l2_f_masked).to(GLOBAL_PT_FLOAT_PRECISION)
                        else:
                            # ``f_use_norm`` selects the residual an atom
                            # contributes: three independent components, or the
                            # single L2 norm of its force-error vector. That
                            # choice sets the label count per atom, which is
                            # exactly the ``ncomp`` the pooled reduction
                            # divides by.
                            if not self.f_use_norm:
                                abs_e = torch.abs(diff_f_3d)
                                quad = 0.5 * torch.square(diff_f_3d)
                                lin = self._huber_delta_force * (
                                    abs_e - 0.5 * self._huber_delta_force
                                )
                                huber_elem = torch.where(
                                    abs_e <= self._huber_delta_force, quad, lin
                                )  # [nf, nloc, 3]
                                huber_ncomp = 3
                            else:
                                norm_2d = torch.linalg.vector_norm(
                                    diff_f_3d.reshape(-1, 3), ord=2, dim=1
                                ).reshape(_nf, _nloc)
                                abs_n = norm_2d
                                quad_n = 0.5 * torch.square(norm_2d)
                                lin_n = self._huber_delta_force * (
                                    abs_n - 0.5 * self._huber_delta_force
                                )
                                huber_elem = torch.where(
                                    abs_n <= self._huber_delta_force, quad_n, lin_n
                                ).reshape(_nf, _nloc, 1)
                                huber_ncomp = 1
                            l_huber_masked = masked_atom_mean(
                                huber_elem, maskf, huber_ncomp
                            )
                            loss += pref_f * l_huber_masked
                    else:
                        if not self.use_huber:
                            loss += (pref_f * l2_force_loss).to(
                                GLOBAL_PT_FLOAT_PRECISION
                            )
                        else:
                            if not self.f_use_norm:
                                l_huber_loss = _huber_from_residual(
                                    diff_f,
                                    delta=self._huber_delta_force,
                                )
                            else:
                                force_diff_norm = torch.linalg.vector_norm(
                                    diff_f.reshape(-1, 3),
                                    ord=2,
                                    dim=1,
                                    keepdim=True,
                                )
                                l_huber_loss = _huber_from_residual(
                                    force_diff_norm,
                                    delta=self._huber_delta_force,
                                )
                            loss += pref_f * l_huber_loss
                    rmse_f = (
                        l2_f_masked.sqrt()
                        if maskf is not None
                        else l2_force_loss.sqrt()
                    )
                    more_loss["rmse_f"] = self.display_if_exist(
                        rmse_f.detach(), find_force
                    )
                elif self.loss_func == "mae":
                    if maskf is not None:
                        diff_f_3d = diff_f.reshape(_nf, _nloc, 3)
                        if not self.f_use_norm:
                            l1_f_masked = masked_atom_mean(
                                torch.abs(diff_f_3d), maskf, 3
                            )
                        else:
                            norm_2d = torch.linalg.vector_norm(
                                diff_f_3d.reshape(-1, 3), ord=2, dim=1
                            ).reshape(_nf, _nloc)
                            # One L2 norm per atom, hence one label per atom.
                            l1_f_masked = masked_atom_mean(
                                norm_2d.reshape(_nf, _nloc, 1), maskf, 1
                            )
                        more_loss["mae_f"] = self.display_if_exist(
                            l1_f_masked.detach(), find_force
                        )
                        loss += (pref_f * l1_f_masked).to(GLOBAL_PT_FLOAT_PRECISION)
                    else:
                        if not self.f_use_norm:
                            l1_force_loss = torch.mean(torch.abs(diff_f))
                        else:
                            l1_force_loss = torch.linalg.vector_norm(
                                diff_f.reshape(-1, 3),
                                ord=2,
                                dim=1,
                                keepdim=True,
                            ).mean()
                        more_loss["mae_f"] = self.display_if_exist(
                            l1_force_loss.detach(), find_force
                        )
                        loss += (pref_f * l1_force_loss).to(GLOBAL_PT_FLOAT_PRECISION)
                else:
                    raise NotImplementedError(
                        f"Loss type {self.loss_func} is not implemented for force loss."
                    )
                if mae:
                    if maskf is not None:
                        diff_f_3d = diff_f.reshape(_nf, _nloc, 3)
                        mae_f = masked_atom_mean(torch.abs(diff_f_3d), maskf, 3)
                    else:
                        mae_f = torch.mean(torch.abs(diff_f))
                    more_loss["mae_f"] = self.display_if_exist(
                        mae_f.detach(), find_force
                    )

            if self.has_pf and "atom_pref" in label:
                atom_pref = label["atom_pref"]
                find_atom_pref = (
                    label.get("find_atom_pref", 0.0) if not self.use_default_pf else 1.0
                )
                effective_find_pf = find_force * find_atom_pref
                pref_pf = pref_pf * effective_find_pf
                atom_pref_reshape = atom_pref.reshape(-1)

                if self.loss_func == "mse":
                    l2_pref_force_loss = (
                        torch.square(diff_f) * atom_pref_reshape
                    ).mean()
                    if not self.inference:
                        more_loss["l2_pref_force_loss"] = self.display_if_exist(
                            l2_pref_force_loss.detach(), effective_find_pf
                        )
                    if maskf is not None:
                        # Idiom 1 with pref weight (ncomp=3).
                        diff_f_3d = diff_f.reshape(_nf, _nloc, 3)
                        pf_3d = atom_pref.reshape(_nf, _nloc, 3)
                        l2_pf_masked = masked_atom_mean(
                            torch.square(diff_f_3d) * pf_3d, maskf, 3
                        )
                        loss += (pref_pf * l2_pf_masked).to(GLOBAL_PT_FLOAT_PRECISION)
                        rmse_pf = l2_pf_masked.sqrt()
                        more_loss["rmse_pf"] = self.display_if_exist(
                            rmse_pf.detach(), effective_find_pf
                        )
                    else:
                        loss += (pref_pf * l2_pref_force_loss).to(
                            GLOBAL_PT_FLOAT_PRECISION
                        )
                        rmse_pf = l2_pref_force_loss.sqrt()
                        more_loss["rmse_pf"] = self.display_if_exist(
                            rmse_pf.detach(), effective_find_pf
                        )
                elif self.loss_func == "mae":
                    l1_pref_force_loss = (torch.abs(diff_f) * atom_pref_reshape).mean()
                    if maskf is not None:
                        diff_f_3d = diff_f.reshape(_nf, _nloc, 3)
                        pf_3d = atom_pref.reshape(_nf, _nloc, 3)
                        l1_pf_masked = masked_atom_mean(
                            torch.abs(diff_f_3d) * pf_3d, maskf, 3
                        )
                        loss += (pref_pf * l1_pf_masked).to(GLOBAL_PT_FLOAT_PRECISION)
                        more_loss["mae_pf"] = self.display_if_exist(
                            l1_pf_masked.detach(), effective_find_pf
                        )
                    else:
                        loss += (pref_pf * l1_pref_force_loss).to(
                            GLOBAL_PT_FLOAT_PRECISION
                        )
                        more_loss["mae_pf"] = self.display_if_exist(
                            l1_pref_force_loss.detach(), effective_find_pf
                        )
                else:
                    raise NotImplementedError(
                        f"Loss type {self.loss_func} is not implemented for atom prefactor force loss."
                    )

            if self.has_gf and "drdq" in label:
                drdq = label["drdq"]
                find_drdq = label.get("find_drdq", 0.0)
                effective_find_gf = find_force * find_drdq
                pref_gf = pref_gf * effective_find_gf
                if maskf is not None:
                    # Mask per-atom forces before projecting onto generalized coords.
                    f_3d = force_pred.reshape(_nf, _nloc, 3) * maskf.reshape(
                        _nf, _nloc, 1
                    )
                    f_hat_3d = force_label.reshape(_nf, _nloc, 3) * maskf.reshape(
                        _nf, _nloc, 1
                    )
                    f_flat = f_3d.reshape(_nf, _nloc * 3)
                    f_hat_flat = f_hat_3d.reshape(_nf, _nloc * 3)
                    drdq_reshape = drdq.reshape(
                        _nf, _nloc * 3, self.numb_generalized_coord
                    )
                    gen_force = torch.einsum("bij,bi->bj", drdq_reshape, f_flat)
                    gen_force_label = torch.einsum(
                        "bij,bi->bj", drdq_reshape, f_hat_flat
                    )
                else:
                    force_reshape_nframes = force_pred.reshape(-1, natoms * 3)
                    force_label_reshape_nframes = force_label.reshape(-1, natoms * 3)
                    drdq_reshape = drdq.reshape(
                        -1, natoms * 3, self.numb_generalized_coord
                    )
                    gen_force_label = torch.einsum(
                        "bij,bi->bj", drdq_reshape, force_label_reshape_nframes
                    )
                    gen_force = torch.einsum(
                        "bij,bi->bj", drdq_reshape, force_reshape_nframes
                    )
                diff_gen_force = gen_force_label - gen_force
                l2_gen_force_loss = torch.square(diff_gen_force).mean()
                if not self.inference:
                    more_loss["l2_gen_force_loss"] = self.display_if_exist(
                        l2_gen_force_loss.detach(), effective_find_gf
                    )
                loss += (pref_gf * l2_gen_force_loss).to(GLOBAL_PT_FLOAT_PRECISION)
                rmse_gf = l2_gen_force_loss.sqrt()
                more_loss["rmse_gf"] = self.display_if_exist(
                    rmse_gf.detach(), effective_find_gf
                )

        if self.has_v and "virial" in model_pred and "virial" in label:
            find_virial = label.get("find_virial", 0.0)
            pref_v = pref_v * find_virial
            v2d = model_pred["virial"].reshape(-1, 9)
            v_hat_2d = label["virial"].reshape(-1, 9)
            diff_v = v_hat_2d - v2d
            if self.loss_func == "mse":
                l2_virial_loss = torch.mean(torch.square(diff_v))
                if not self.inference:
                    more_loss["l2_virial_loss"] = self.display_if_exist(
                        l2_virial_loss.detach(), find_virial
                    )
                if maskf is not None:
                    # Idiom 2 (extensive, k=9): per-frame normalization.
                    se_v = torch.square(diff_v)  # [nf, 9]
                    per_frame_v = per_frame_component_mean(se_v)  # [nf]
                    if not self.use_huber:
                        loss += pref_v * torch.mean(per_frame_v * inv**norm_exp)
                    else:
                        inv_col = inv.reshape(_nf, 1)
                        l_huber_v = custom_huber_loss(
                            inv_col * v2d,
                            inv_col * v_hat_2d,
                            delta=self._huber_delta_virial,
                        )
                        loss += pref_v * l_huber_v
                    rmse_v = torch.sqrt(torch.mean(per_frame_v * inv**2))
                    more_loss["rmse_v"] = self.display_if_exist(
                        rmse_v.detach(), find_virial
                    )
                else:
                    if not self.use_huber:
                        loss += atom_norm**norm_exp * (pref_v * l2_virial_loss)
                    else:
                        l_huber_loss = custom_huber_loss(
                            atom_norm * v2d.reshape(-1),
                            atom_norm * v_hat_2d.reshape(-1),
                            delta=self._huber_delta_virial,
                        )
                        loss += pref_v * l_huber_loss
                    rmse_v = l2_virial_loss.sqrt() * atom_norm
                    more_loss["rmse_v"] = self.display_if_exist(
                        rmse_v.detach(), find_virial
                    )
            elif self.loss_func == "mae":
                l1_virial_loss = F.l1_loss(
                    v_hat_2d.reshape(-1),
                    v2d.reshape(-1),
                    reduction="mean",
                )
                if maskf is not None:
                    per_frame_v = per_frame_component_mean(torch.abs(diff_v))  # [nf]
                    l1_v_masked = torch.mean(per_frame_v * inv)
                    loss += pref_v * l1_v_masked
                    more_loss["mae_v"] = self.display_if_exist(
                        l1_v_masked.detach(), find_virial
                    )
                else:
                    loss += atom_norm * (pref_v * l1_virial_loss)
                    more_loss["mae_v"] = self.display_if_exist(
                        l1_virial_loss.detach() * atom_norm,
                        find_virial,
                    )
            else:
                raise NotImplementedError(
                    f"Loss type {self.loss_func} is not implemented for virial loss."
                )
            if mae:
                if maskf is not None:
                    per_frame_v = per_frame_component_mean(torch.abs(diff_v))
                    mae_v = torch.mean(per_frame_v * inv)
                else:
                    mae_v = torch.mean(torch.abs(diff_v)) * atom_norm
                more_loss["mae_v"] = self.display_if_exist(mae_v.detach(), find_virial)

        if self.has_ae and "atom_energy" in model_pred and "atom_ener" in label:
            atom_ener = model_pred["atom_energy"]
            atom_ener_label = label["atom_ener"]
            find_atom_ener = label.get("find_atom_ener", 0.0)
            pref_ae = pref_ae * find_atom_ener
            atom_ener_reshape = atom_ener.reshape(-1)
            atom_ener_label_reshape = atom_ener_label.reshape(-1)

            if self.loss_func == "mse":
                l2_atom_ener_loss = torch.square(
                    atom_ener_label_reshape - atom_ener_reshape
                ).mean()
                if not self.inference:
                    more_loss["l2_atom_ener_loss"] = self.display_if_exist(
                        l2_atom_ener_loss.detach(), find_atom_ener
                    )
                if maskf is not None:
                    # Idiom 1 (per-atom masked mean, ncomp=1).
                    ae_2d = atom_ener.reshape(_nf, _nloc)
                    ae_hat_2d = atom_ener_label.reshape(_nf, _nloc)
                    l2_ae_masked = masked_atom_mean(
                        torch.square(ae_hat_2d - ae_2d)[:, :, None], maskf, 1
                    )
                    if not self.use_huber:
                        loss += (pref_ae * l2_ae_masked).to(GLOBAL_PT_FLOAT_PRECISION)
                    else:
                        diff_ae = ae_hat_2d - ae_2d
                        abs_ae = torch.abs(diff_ae)
                        quad_ae = 0.5 * torch.square(diff_ae)
                        lin_ae = self._huber_delta_energy * (
                            abs_ae - 0.5 * self._huber_delta_energy
                        )
                        huber_ae = torch.where(
                            abs_ae <= self._huber_delta_energy, quad_ae, lin_ae
                        )
                        l_huber_ae = masked_atom_mean(huber_ae[:, :, None], maskf, 1)
                        loss += pref_ae * l_huber_ae
                    rmse_ae = l2_ae_masked.sqrt()
                    more_loss["rmse_ae"] = self.display_if_exist(
                        rmse_ae.detach(), find_atom_ener
                    )
                else:
                    if not self.use_huber:
                        loss += (pref_ae * l2_atom_ener_loss).to(
                            GLOBAL_PT_FLOAT_PRECISION
                        )
                    else:
                        l_huber_loss = custom_huber_loss(
                            atom_ener_reshape,
                            atom_ener_label_reshape,
                            delta=self._huber_delta_energy,
                        )
                        loss += pref_ae * l_huber_loss
                    rmse_ae = l2_atom_ener_loss.sqrt()
                    more_loss["rmse_ae"] = self.display_if_exist(
                        rmse_ae.detach(), find_atom_ener
                    )
            elif self.loss_func == "mae":
                l1_atom_ener_loss = F.l1_loss(
                    atom_ener_reshape,
                    atom_ener_label_reshape,
                    reduction="mean",
                )
                if maskf is not None:
                    ae_2d = atom_ener.reshape(_nf, _nloc)
                    ae_hat_2d = atom_ener_label.reshape(_nf, _nloc)
                    l1_ae_masked = masked_atom_mean(
                        torch.abs(ae_hat_2d - ae_2d)[:, :, None], maskf, 1
                    )
                    loss += (pref_ae * l1_ae_masked).to(GLOBAL_PT_FLOAT_PRECISION)
                    more_loss["mae_ae"] = self.display_if_exist(
                        l1_ae_masked.detach(), find_atom_ener
                    )
                else:
                    loss += (pref_ae * l1_atom_ener_loss).to(GLOBAL_PT_FLOAT_PRECISION)
                    more_loss["mae_ae"] = self.display_if_exist(
                        l1_atom_ener_loss.detach(), find_atom_ener
                    )
            else:
                raise NotImplementedError(
                    f"Loss type {self.loss_func} is not implemented for atomic energy loss."
                )

        if self.has_h and "hessian" in model_pred and "hessian" in label:
            find_hessian = label.get("find_hessian", 0.0)
            pref_h = pref_h * find_hessian
            if maskf is not None:
                hessian_shape = (_nf, _nloc * 3, _nloc * 3)
                diff_h = label["hessian"].reshape(hessian_shape) - model_pred[
                    "hessian"
                ].reshape(hessian_shape)
                # Both Cartesian axes must refer to real atoms for a Hessian
                # element to contribute to the loss or display denominator.
                l2_hessian_loss = masked_pair_mean(torch.square(diff_h), maskf, ncomp=3)
            else:
                diff_h = label["hessian"].reshape(-1) - model_pred["hessian"].reshape(
                    -1
                )
                l2_hessian_loss = torch.mean(torch.square(diff_h))
            if not self.inference:
                more_loss["l2_hessian_loss"] = self.display_if_exist(
                    l2_hessian_loss.detach(), find_hessian
                )
            mae_h = None
            if self.loss_func == "mae" or mae:
                if maskf is not None:
                    mae_h = masked_pair_mean(torch.abs(diff_h), maskf, ncomp=3)
                else:
                    mae_h = torch.mean(torch.abs(diff_h))
            if self.loss_func == "mse":
                loss += pref_h * l2_hessian_loss
            elif self.loss_func == "mae":
                loss += pref_h * mae_h
            else:
                raise NotImplementedError(
                    f"Loss type {self.loss_func} is not implemented for hessian loss."
                )
            more_loss["rmse_h"] = self.display_if_exist(
                l2_hessian_loss.sqrt().detach(), find_hessian
            )
            if mae:
                more_loss["mae_h"] = self.display_if_exist(mae_h.detach(), find_hessian)

        if entropy_enabled and "ele_entropy" not in model_pred:
            raise ValueError("Entropy fitting requires model.electronic_temperature.")
        if entropy_enabled and not entropy_supervised:
            # Keep backward valid when entropy is the only enabled loss.
            if not loss.requires_grad:
                loss += model_pred["energy"].reshape(-1)[:0].sum()
            prefix = "rmse" if self.loss_func == "mse" else "mae"
            for term, enabled in (("se", self.has_se), ("ts", self.has_ts)):
                if enabled:
                    more_loss[f"{prefix}_{term}"] = torch.nan
                    if self.loss_func == "mse" and not self.inference:
                        more_loss[f"l2_{term}_loss"] = torch.nan
        entropy_atom_norm = inv.reshape(-1, 1) if maskf is not None else atom_norm
        if self.has_se and entropy_supervised:
            pref_se = pref_se * find_entropy
            se_pred = model_pred["ele_entropy"]
            diff_se = se_pred - label["ele_entropy"].reshape_as(se_pred)
            if self.loss_func == "mse":
                weighted_se = fparam.to(se_pred) * diff_se.square()
                if not self.inference:
                    more_loss["l2_se_loss"] = self.display_if_exist(
                        weighted_se.mean().detach(), find_entropy
                    )
                loss += pref_se * (weighted_se * entropy_atom_norm**norm_exp).mean()
                rmse_se = (diff_se * entropy_atom_norm).square().mean().sqrt()
                more_loss["rmse_se"] = self.display_if_exist(
                    rmse_se.detach(), find_entropy
                )
            elif self.loss_func == "mae":
                abs_se = diff_se.abs() * entropy_atom_norm
                loss += pref_se * (fparam.to(se_pred) * abs_se).mean()
                more_loss["mae_se"] = self.display_if_exist(
                    abs_se.mean().detach(),
                    find_entropy,
                )
            else:
                raise NotImplementedError(
                    f"Loss type {self.loss_func} is not implemented for "
                    "electronic entropy loss."
                )

        if self.has_ts and entropy_supervised:
            entropy = model_pred["ele_entropy"]
            ts_label = fparam.to(entropy) * label["ele_entropy"].reshape_as(entropy)
            residual = fparam.to(entropy) * entropy - ts_label
            if self.relative_ts is not None:
                residual = residual / (ts_label.abs() + self.relative_ts)
            if self.loss_func == "mse":
                squared_ts = residual.square()
                loss += (
                    pref_ts
                    * find_entropy
                    * (squared_ts * entropy_atom_norm**norm_exp).mean()
                )
                if not self.inference:
                    more_loss["l2_ts_loss"] = self.display_if_exist(
                        squared_ts.mean().detach(), find_entropy
                    )
                more_loss["rmse_ts"] = self.display_if_exist(
                    (residual.detach() * entropy_atom_norm).square().mean().sqrt(),
                    find_entropy,
                )
            elif self.loss_func == "mae":
                ts_loss = (residual.abs() * entropy_atom_norm).mean()
                loss += pref_ts * find_entropy * ts_loss
                more_loss["mae_ts"] = self.display_if_exist(
                    ts_loss.detach(), find_entropy
                )
            else:
                raise NotImplementedError(
                    f"Loss type {self.loss_func} is not implemented for entropy fitting."
                )

        if not self.inference:
            more_loss["rmse"] = torch.sqrt(loss.detach())
        return model_pred, loss, more_loss

    @property
    def training_metric_names(self) -> tuple[str, ...]:
        """Return configured energy, force, virial and Hessian metrics."""
        prefix = "rmse" if self.loss_func == "mse" else "mae"
        names = () if self.inference else ("rmse",)
        names += tuple(
            f"{prefix}_{term}"
            for term in ("e", "f", "v", "ae", "pf", "se", "ts")
            if getattr(self, f"has_{term}")
        )
        return names + tuple(
            f"rmse_{term}" for term in ("gf", "h") if getattr(self, f"has_{term}")
        )

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        label_requirement = []
        if self.has_e:
            label_requirement.append(
                DataRequirementItem(
                    "energy",
                    ndof=1,
                    atomic=False,
                    must=False,
                    high_prec=True,
                )
            )
        if self.has_f or self.has_pf or self.relative_f is not None or self.has_gf:
            label_requirement.append(
                DataRequirementItem(
                    "force",
                    ndof=3,
                    atomic=True,
                    must=False,
                    high_prec=False,
                )
            )
        if self.has_v:
            label_requirement.append(
                DataRequirementItem(
                    "virial",
                    ndof=9,
                    atomic=False,
                    must=False,
                    high_prec=False,
                )
            )
        if self.has_ae:
            label_requirement.append(
                DataRequirementItem(
                    "atom_ener",
                    ndof=1,
                    atomic=True,
                    must=False,
                    high_prec=False,
                )
            )
        if self.has_pf:
            label_requirement.append(
                DataRequirementItem(
                    "atom_pref",
                    ndof=1,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    repeat=3,
                    default=1.0,
                    source_policy="default" if self.use_default_pf else "tracked",
                )
            )
        if self.has_gf > 0:
            label_requirement.append(
                DataRequirementItem(
                    "drdq",
                    ndof=self.numb_generalized_coord * 3,
                    atomic=True,
                    must=False,
                    high_prec=False,
                )
            )
        if self.enable_atom_ener_coeff:
            label_requirement.append(
                DataRequirementItem(
                    "atom_ener_coeff",
                    ndof=1,
                    atomic=True,
                    must=False,
                    high_prec=False,
                    default=1.0,
                    source_policy="default",
                )
            )
        if self.has_h:
            label_requirement.append(
                DataRequirementItem(
                    "hessian",
                    ndof=1,
                    atomic=False,
                    must=False,
                    high_prec=False,
                    special_shape="hessian",
                )
            )
        if self.has_se or self.has_ts:
            label_requirement.append(
                DataRequirementItem(
                    "ele_entropy",
                    ndof=1,
                    atomic=False,
                    must=False,
                    high_prec=True,
                )
            )
        return label_requirement

    def serialize(self) -> dict:
        """Serialize the loss module.

        Returns
        -------
        dict
            The serialized loss module
        """
        data = {
            "@class": "EnergyLoss",
            "@version": 6 if (self.has_se or self.has_ts) else (5 if self.has_h else 4),
            "starter_learning_rate": self.starter_learning_rate,
            "start_pref_e": self.start_pref_e,
            "limit_pref_e": self.limit_pref_e,
            "start_pref_f": self.start_pref_f,
            "limit_pref_f": self.limit_pref_f,
            "start_pref_v": self.start_pref_v,
            "limit_pref_v": self.limit_pref_v,
            "start_pref_ae": self.start_pref_ae,
            "limit_pref_ae": self.limit_pref_ae,
            "start_pref_pf": self.start_pref_pf,
            "limit_pref_pf": self.limit_pref_pf,
            "relative_f": self.relative_f,
            "enable_atom_ener_coeff": self.enable_atom_ener_coeff,
            "start_pref_gf": self.start_pref_gf,
            "limit_pref_gf": self.limit_pref_gf,
            "numb_generalized_coord": self.numb_generalized_coord,
            "use_huber": self.use_huber,
            "huber_delta": self.huber_delta,
            "loss_func": self.loss_func,
            "f_use_norm": self.f_use_norm,
            "use_default_pf": self.use_default_pf,
            "intensive_ener_virial": self.intensive_ener_virial,
        }
        if self.has_h:
            data["start_pref_h"] = self.start_pref_h
            data["limit_pref_h"] = self.limit_pref_h
        if self.has_se or self.has_ts:
            data.update(
                start_pref_se=self.start_pref_se,
                limit_pref_se=self.limit_pref_se,
                start_pref_ts=self.start_pref_ts,
                limit_pref_ts=self.limit_pref_ts,
                relative_ts=self.relative_ts,
            )
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "TaskLoss":
        """Deserialize the loss module.

        Parameters
        ----------
        data : dict
            The serialized loss module

        Returns
        -------
        Loss
            The deserialized loss module
        """
        data = data.copy()
        version = data.pop("@version")
        check_version_compatibility(version, 6, 1)
        data.pop("@class")
        # Handle backward compatibility for older versions without intensive_ener_virial
        if version < 3:
            data.setdefault("intensive_ener_virial", False)
        if version < 5:
            data.setdefault("start_pref_h", 0.0)
            data.setdefault("limit_pref_h", 0.0)
        return cls(**data)


class EnergyHessianStdLoss(EnergyStdLoss):
    """Backward-compatible name for the unified energy loss."""
