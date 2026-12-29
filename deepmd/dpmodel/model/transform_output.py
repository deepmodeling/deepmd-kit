# SPDX-License-Identifier: LGPL-3.0-or-later


import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_scatter_sum,
)
from deepmd.dpmodel.common import (
    GLOBAL_ENER_FLOAT_PRECISION,
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
    get_deriv_name,
    get_deriv_name_mag,
    get_hessian_name,
    get_reduce_name,
)


def reduce_dense_output(
    values: Array,
    definition: OutputVariableDef,
    mask: Array | None,
) -> Array:
    """Reduce dense atomic values with shape (nf, nloc, *shape) per frame.

    The caller selects the accumulation precision. Intensive outputs use
    the same valid atoms for the sum and the count. An empty selection has
    a zero sum and a unit divisor, including in reverse-mode differentiation.
    """
    xp = array_api_compat.array_namespace(values)
    atom_axis = -(len(definition.shape) + 1)
    if not definition.intensive:
        return xp.sum(values, axis=atom_axis)
    if mask is None:
        count = xp.full(
            (),
            values.shape[atom_axis],
            dtype=values.dtype,
            device=array_api_compat.device(values),
        )
    else:
        valid = xp.astype(mask, xp.bool, copy=False)
        valid = xp.reshape(valid, tuple(valid.shape) + (1,) * len(definition.shape))
        values = xp.where(valid, values, 0.0)
        count = xp.sum(xp.astype(valid, values.dtype), axis=atom_axis)
    total = xp.sum(values, axis=atom_axis)
    return total / xp.maximum(count, xp.ones_like(count))


def fit_output_to_model_output(
    fit_ret: dict[str, Array],
    fit_output_def: FittingOutputDef,
    coord_ext: Array,
    do_atomic_virial: bool = False,
    mask: Array | None = None,
) -> dict[str, Array]:
    """Transform the output of the fitting network to
    the model output.

    """
    xp = array_api_compat.get_namespace(coord_ext)
    # GLOBAL_ENER_FLOAT_PRECISION is a NumPy dtype class.  Array namespaces such
    # as Torch require their own dtype object even when the precision name is the
    # same, so resolve it before casting any backend array.
    energy_dtype = get_xp_precision(
        xp, RESERVED_PRECISION_DICT[GLOBAL_ENER_FLOAT_PRECISION]
    )
    model_ret = dict(fit_ret.items())
    for kk, vv in fit_ret.items():
        vdef = fit_output_def[kk]
        if vdef.reducible:
            model_ret[get_reduce_name(kk)] = reduce_dense_output(
                xp.astype(vv, energy_dtype, copy=False), vdef, mask
            )
            if vdef.r_differentiable:
                kk_derv_r, kk_derv_c = get_deriv_name(kk)
                # name-holders
                model_ret[kk_derv_r] = None
            if vdef.c_differentiable:
                assert vdef.r_differentiable
                kk_derv_r, kk_derv_c = get_deriv_name(kk)
                model_ret[kk_derv_c] = None
    return model_ret


def get_leading_dims(
    vv: Array,
    vdef: OutputVariableDef,
) -> list[int]:
    """Get the dimensions of nf x nloc.

    Parameters
    ----------
    vv : Array
        The input array from which to compute the leading dimensions.
    vdef : OutputVariableDef
        The output variable definition containing the shape to exclude from `vv`.

    Returns
    -------
    list
        A list of leading dimensions of `vv`, excluding the last `len(vdef.shape)` dimensions.
    """
    vshape = vv.shape
    return list(vshape[: (len(vshape) - len(vdef.shape))])


def _sum_to_local(
    derivative: Array, mapping: Array, nloc: int, *, axis: int = 1
) -> Array:
    """Sum image contributions along one atom axis in the derivative's dtype.

    The derivative has the precision of the differentiated input, which
    can differ from the precision of the atomic prediction. The owner map
    has shape (nf, nall) and broadcasts over all other output dimensions.
    """
    xp = array_api_compat.array_namespace(derivative)
    shape = list(derivative.shape)
    shape[axis] = nloc
    local = xp.zeros(
        tuple(shape), dtype=derivative.dtype, device=array_api_compat.device(derivative)
    )
    index_shape = [1] * derivative.ndim
    index_shape[0], index_shape[axis] = mapping.shape
    index = xp.broadcast_to(xp.reshape(mapping, tuple(index_shape)), derivative.shape)
    return xp_scatter_sum(local, axis, index, derivative)


def communicate_extended_output(
    model_ret: dict[str, Array],
    model_output_def: ModelOutputDef,
    mapping: Array,
    do_atomic_virial: bool = False,
) -> dict[str, Array]:
    """Return derivatives of local and ghost atoms to their local owners."""
    xp = array_api_compat.get_namespace(mapping)
    local = {}
    for name in model_output_def.keys_outp():
        value = model_ret[name]
        definition = model_output_def[name]
        local[name] = value
        if not definition.reducible:
            continue
        reduced = get_reduce_name(name)
        local[reduced] = model_ret[reduced]
        if not definition.r_differentiable:
            continue

        nloc = get_leading_dims(value, definition)[1]
        force, virial = get_deriv_name(name)
        fields = (force, virial) if definition.c_differentiable else (force,)
        for index, field in enumerate(fields):
            derivative = model_ret.get(field)
            if derivative is None:
                local[field] = None
                continue
            local[field] = _sum_to_local(derivative, mapping, nloc)
            if definition.magnetic:
                magnetic = get_deriv_name_mag(name)[index]
                magnetic_derivative = model_ret.get(magnetic)
                if magnetic_derivative is not None:
                    local[magnetic] = _sum_to_local(magnetic_derivative, mapping, nloc)

        if definition.r_hessian:
            key = get_hessian_name(name)
            hessian = model_ret.get(key)
            if hessian is not None:
                # Both atom axes of (nf, *shape, nall, 3, nall, 3) map
                # independently before the Cartesian components are flattened.
                for axis in (hessian.ndim - 4, hessian.ndim - 2):
                    hessian = _sum_to_local(hessian, mapping, nloc, axis=axis)
                hessian = xp.reshape(hessian, (*hessian.shape[:-4], nloc * 3, nloc * 3))
            local[key] = hessian
        if definition.c_differentiable:
            atomic = local[virial]
            local[get_reduce_name(virial)] = (
                xp.sum(atomic, axis=1) if atomic is not None else None
            )
            if not do_atomic_virial:
                del local[virial]

    if "mask_mag" in model_ret:
        nloc = local[next(iter(model_output_def.keys_outp()))].shape[1]
        local["mask_mag"] = model_ret["mask_mag"][:, :nloc]
    return local
