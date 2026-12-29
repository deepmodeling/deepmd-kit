# SPDX-License-Identifier: LGPL-3.0-or-later

import torch

from deepmd.dpmodel import (
    FittingOutputDef,
    OutputVariableDef,
    get_deriv_name,
    get_reduce_name,
)
from deepmd.dpmodel.model.transform_output import (
    reduce_dense_output,
)
from deepmd.pt_expt.model.coordinate_virial import (
    cartesian_force,
    center_gradient,
    relative_virial_correction,
)
from deepmd.pt_expt.runtime import (
    env,
)


def atomic_virial_corr(
    extended_coord: torch.Tensor,
    atom_energy: torch.Tensor,
    *,
    centers: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project local atomic energies onto all extended coordinate rows."""
    positions = extended_coord if centers is None else centers
    # An explicit partition keeps the center axis identical to the energy
    # axis during dynamic export, including when there are no ghost rows.
    nloc = atom_energy.shape[1]
    local, _ = positions.detach().split([nloc, positions.shape[1] - nloc], dim=1)
    return center_gradient(atom_energy[..., 0], extended_coord, local)


def task_deriv_one(
    atom_energy: torch.Tensor,
    energy: torch.Tensor,
    extended_coord: torch.Tensor,
    do_virial: bool = True,
    do_atomic_virial: bool = False,
    create_graph: bool = True,
    *,
    molecule_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiate a scalar output on rectangular extended coordinates."""
    force = cartesian_force(energy, extended_coord, create_graph=create_graph)
    if not do_virial:
        return force, None

    # Padding may carry nonfinite coordinates even when its force is zero.
    positions = extended_coord
    if molecule_mask is not None:
        positions = torch.where(molecule_mask[..., None], positions, 0.0)
    virial = force.unsqueeze(-1) * positions.unsqueeze(-2)
    if do_atomic_virial:
        correction = atomic_virial_corr(extended_coord, atom_energy, centers=positions)
        if molecule_mask is not None:
            valid = molecule_mask[..., None, None]
            correction = relative_virial_correction(
                torch.where(valid, correction, 0.0), molecule_mask.sum(dim=1)
            )
            correction = torch.where(valid, correction, 0.0)
        virial = virial + correction
    return force, virial.flatten(-2)


def get_leading_dims(
    vv: torch.Tensor,
    vdef: OutputVariableDef,
) -> list[int]:
    """Get the dimensions of nf x nloc."""
    vshape = vv.shape
    return list(vshape[: (len(vshape) - len(vdef.shape))])


def take_deriv(
    vv: torch.Tensor,
    svv: torch.Tensor,
    vdef: OutputVariableDef,
    coord_ext: torch.Tensor,
    do_virial: bool = False,
    do_atomic_virial: bool = False,
    create_graph: bool = True,
    *,
    molecule_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    size = 1
    for ii in vdef.shape:
        size *= ii
    vv1 = vv.view(list(get_leading_dims(vv, vdef)) + [size])  # noqa: RUF005
    svv1 = svv.view(list(get_leading_dims(svv, vdef)) + [size])  # noqa: RUF005
    split_vv1 = torch.split(vv1, [1] * size, dim=-1)
    split_svv1 = torch.split(svv1, [1] * size, dim=-1)
    split_ff, split_avir = [], []
    for vvi, svvi in zip(split_vv1, split_svv1):
        # nf x nloc x 3, nf x nloc x 9
        ffi, aviri = task_deriv_one(
            vvi,
            svvi,
            coord_ext,
            do_virial=do_virial,
            do_atomic_virial=do_atomic_virial,
            create_graph=create_graph,
            molecule_mask=molecule_mask,
        )
        # nf x nloc x 1 x 3, nf x nloc x 1 x 9
        ffi = ffi.unsqueeze(-2)
        split_ff.append(ffi)
        if do_virial:
            assert aviri is not None
            aviri = aviri.unsqueeze(-2)
            split_avir.append(aviri)
    # nf x nall x v_dim x 3, nf x nall x v_dim x 9
    out_lead_shape = list(coord_ext.shape[:-1]) + vdef.shape
    ff = torch.concat(split_ff, dim=-2).view(out_lead_shape + [3])  # noqa: RUF005
    if do_virial:
        avir = torch.concat(split_avir, dim=-2).view(out_lead_shape + [9])  # noqa: RUF005
    else:
        avir = None
    return ff, avir


def fit_output_to_model_output(
    fit_ret: dict[str, torch.Tensor],
    fit_output_def: FittingOutputDef,
    coord_ext: torch.Tensor,
    do_atomic_virial: bool = False,
    create_graph: bool = True,
    mask: torch.Tensor | None = None,
    extended_coord_corr: torch.Tensor | None = None,
    *,
    compute_force: bool = True,
    compute_virial: bool = True,
    molecule_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Reduce site predictions and differentiate only the requested quantities.

    A molecule mask identifies the physical sites of complete nonperiodic
    frames. The translation projection requires all sites of each frame and
    does not apply to the extended rows of a decomposed system.
    """
    redu_prec = env.GLOBAL_PT_ENER_FLOAT_PRECISION
    model_ret = dict(fit_ret.items())
    for kk, vv in fit_ret.items():
        vdef = fit_output_def[kk]
        if vdef.reducible:
            kk_redu = get_reduce_name(kk)
            model_ret[kk_redu] = reduce_dense_output(vv.to(redu_prec), vdef, mask)
            virial = vdef.c_differentiable and compute_virial
            if vdef.r_differentiable and (compute_force or virial):
                kk_derv_r, kk_derv_c = get_deriv_name(kk)
                dr, dc = take_deriv(
                    vv,
                    model_ret[kk_redu],
                    vdef,
                    coord_ext,
                    do_virial=virial,
                    do_atomic_virial=do_atomic_virial,
                    create_graph=create_graph,
                    molecule_mask=molecule_mask,
                )
                if compute_force:
                    model_ret[kk_derv_r] = dr
                if virial:
                    assert dc is not None
                    if extended_coord_corr is not None:
                        dc_corr = (
                            dr.squeeze(-2).unsqueeze(-1)
                            @ extended_coord_corr.unsqueeze(-2).to(dr.dtype)
                        ).view(list(dc.shape[:-2]) + [1, 9])  # noqa: RUF005
                        dc = dc + dc_corr
                    model_ret[kk_derv_c] = dc
                    model_ret[kk_derv_c + "_redu"] = torch.sum(
                        model_ret[kk_derv_c].to(redu_prec), dim=1
                    )
    return model_ret
