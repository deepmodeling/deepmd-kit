# SPDX-License-Identifier: LGPL-3.0-or-later
"""Long-range latent-charge modules on the DPA4C graph lower (pt_expt)."""

import copy
import json
import os
import pathlib
import subprocess
import sys
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    ALL_PAIRS,
    PME_MESH,
    build_pair_graph,
    build_topologies,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.execution.tracing import (
    compile_graph,
)
from deepmd.pt_expt.kernels import long_range as long_range_kernels
from deepmd.pt_expt.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    CanonicalStatus,
    resolve_canonical_lower,
)
from deepmd.pt_expt.train.training import (
    _CompiledModel,
    _get_model_structure_key,
    model_change_out_bias,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt_expt.utils import (
    env,
    serialization,
)
from deepmd.pt_expt.utils.serialization import (
    check_mesh_compile_torch_version,
    check_mesh_freeze_torch_version,
    compressed_export_unsupported_reason,
    deserialize_to_file,
    mesh_compile_supported,
    mesh_freeze_supported,
    serialize_from_file,
)

from ...dpa4_fixtures import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from ..compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)

KERNELS = {
    "les": {"type": "les", "alpha": 0.8},
    "sog": {"type": "sog", "amplitude": [0.7, -0.2, 0.1], "width": [0.8, 1.7, 3.2]},
}
CHANNELS = {"les": 1, "sog": 3}
NEUTRAL = {"source": "neutral"}


def _descriptor_blocks(descriptor: str) -> tuple[dict, dict]:
    """The descriptor and fitting blocks of one model kind."""
    if descriptor == "dpa4":
        config = dpa4_model_config()
        return config["descriptor"], config["fitting_net"]
    return (
        {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        },
        {"type": "ener", "neuron": [16, 16], "precision": "float64", "seed": 19},
    )


def _config(
    kernel: str = "les",
    constraint: dict | None = NEUTRAL,
    descriptor: str = "dpa4c",
    module: str = "latent_charge",
) -> dict:
    """Small float64 model with a long-range module."""
    descriptor_block, fitting_block = _descriptor_blocks(descriptor)
    config = {
        "type_map": ["A", "B"],
        "descriptor": descriptor_block,
        "fitting_net": fitting_block,
        "long_range": {
            "type": module,
            "charge_net": {"neuron": [8, 8], "precision": "float64", "seed": 23},
            "kernel": copy.deepcopy(KERNELS[kernel]),
            "charge_constraint": copy.deepcopy(constraint),
        },
    }
    if module == "latent_charge":
        config["long_range"]["channels"] = CHANNELS[kernel]
    if descriptor == "dpa4":
        # The dedicated DPA4 model type selects the DPA4 builder, which passes
        # the long-range block to the same module factory as every other model.
        config["type"] = "dpa4"
    return config


def _model(kernel: str = "les", **kwargs: object) -> torch.nn.Module:
    return get_model(_config(kernel, **kwargs)).to(env.DEVICE).eval()


def _message_sensitive(model: torch.nn.Module, seed: int = 99) -> torch.nn.Module:
    """Replace the DPA4 descriptor of ``model`` with one whose zero-init residuals are jittered.

    DPA4 zero-initializes its residual output projections, which leaves a
    freshly constructed descriptor independent of its neighbor edges; a
    derivative check of the learned energy that route would then be vacuous.
    Jittering every exactly-zero float array of the serialized descriptor
    makes its read-out depend on the geometry, so the charges respond to it.
    The descriptor is replaced in place; the same model object is returned.
    """
    descriptor = model.atomic_model.descriptor
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    model.atomic_model.descriptor = (
        DescrptDPA4.deserialize(data).to(env.DEVICE).train(descriptor.training)
    )
    return model


def _tensor(x: np.ndarray, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    return torch.tensor(x, dtype=dtype, device=env.DEVICE)


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Three frames of 6, 3 and 5 real atoms, padded to a common width."""
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 6.0, (3, 6, 3))
    atype = np.array(
        [[0, 1, 0, 1, 1, 0], [1, 0, 0, -1, -1, -1], [0, 0, 1, 1, 0, -1]],
        dtype=np.int64,
    )
    return _tensor(coord), _tensor(atype, torch.int64)


def _set_constant_charges(model: torch.nn.Module, charges: list[float]) -> None:
    """Zero every network weight and give the atoms of each type a fixed charge.

    The energy is then the long-range pair sum alone, of charges that do not
    depend on the geometry; the kernel keeps its configured parameters.
    """
    with torch.no_grad():
        for name, parameter in model.atomic_model.named_parameters():
            if ".kernel." not in f".{name}":
                parameter.zero_()
        bias = model.atomic_model.long_range.charge_net.bias_atom_e
        bias.zero_()
        bias[:, 0] = torch.as_tensor(charges, dtype=bias.dtype)


def _reference_energy(coord: np.ndarray, charge: np.ndarray, kernel: str) -> float:
    """Direct pair sum of the latent-charge energy of one frame, in eV."""
    energy = 0.0
    for i in range(len(coord)):
        for j in range(i + 1, len(coord)):
            r = np.linalg.norm(coord[i] - coord[j])
            if kernel == "les":
                from scipy.special import (
                    erf,
                )

                k = erf(0.8 * r) / r
            else:
                amplitude = np.array([0.7, -0.2, 0.1])
                width = np.array([0.8, 1.7, 3.2])
                k = np.sum(amplitude * np.exp(-(r**2) / (2 * width**2)))
            energy += COULOMB_CONSTANT * float(charge[i] @ charge[j]) * k
    return energy


def _bridged_config(kernel: str = "les") -> dict:
    """The long-range model of :func:`_config`, bridged with ZBL on real elements."""
    config = _config(kernel, constraint=None)
    config["type_map"] = ["O", "H"]
    config["bridging_method"] = "ZBL"
    return config


def test_bridged_force_matches_finite_differences() -> None:
    """The composition differentiates the complete energy once through the shared graph."""
    config = _bridged_config("les")
    # The clamp freezes the separation the descriptor reads below its inner
    # fraction, which would put a kink into the energy along a finite step.
    config["bridging_clamp"] = None
    model = get_model(config).to(env.DEVICE).eval()
    rng = np.random.default_rng(5)
    coord = rng.uniform(0.4, 2.2, (1, 4, 3))
    atype = np.array([[0, 1, 0, 1]])
    atype_t = _tensor(atype, torch.int64)
    out = model(_tensor(coord), atype_t)

    def energy(c: np.ndarray) -> float:
        return model(_tensor(c), atype_t)["energy"].item()

    h = 1e-5
    force_fd = np.zeros((4, 3))
    for i in range(4):
        for d in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[0, i, d] += h
            minus[0, i, d] -= h
            force_fd[i, d] = -(energy(plus) - energy(minus)) / (2 * h)
    np.testing.assert_allclose(
        out["force"][0].detach().cpu().numpy(), force_fd, atol=1e-8
    )


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_energy_matches_direct_pair_sum(kernel: str, descriptor: str) -> None:
    """With fixed charges the energy is the documented pair sum, attributed half per atom."""
    model = _model(kernel, constraint=None, descriptor=descriptor)
    _set_constant_charges(model, [1.0, -0.5])
    coord = np.array([[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 2.1, 0.4]]])
    atype = np.array([[0, 1, 1]])
    out = model(_tensor(coord), _tensor(atype, torch.int64))
    charge = np.zeros((3, CHANNELS[kernel]))
    charge[:, 0] = [1.0, -0.5, -0.5]
    expected = _reference_energy(coord[0], charge, kernel)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-12)
    np.testing.assert_allclose(
        out["atom_energy"].sum().item(), expected, rtol=1e-12, atol=1e-14
    )


@pytest.mark.parametrize("condition", ["aparam", "case_embd"])
def test_charges_follow_the_fitting_conditions(condition: str) -> None:
    """The charge network reads the atomic parameters and the case of the energy fitting.

    The long-range energy is the model less the short-range model of the same
    seeds; it changes with the atomic parameters of the atoms and with the
    case that a multi-task model selects.
    """
    config = _config("les", constraint=None)
    # Two atomic parameters, or the one-hot embedding of two cases.
    key = "numb_aparam" if condition == "aparam" else "dim_case_embd"
    config["fitting_net"][key] = 2
    short_range_config = copy.deepcopy(config)
    short_range_config.pop("long_range")
    model = get_model(config).to(env.DEVICE).eval()
    # The same seeds give the short-range networks of both models.
    short_range = get_model(short_range_config).to(env.DEVICE).eval()
    neutral = copy.deepcopy(model)
    with torch.no_grad():
        for parameter in neutral.atomic_model.long_range.charge_net.parameters():
            parameter.zero_()
    coord, atype = _batch(seed=7)
    long_range_energy = []
    for value in (0, 1):
        kwargs = {}
        if condition == "aparam":
            kwargs["aparam"] = torch.full(
                (*atype.shape, 2), 1.5 * value, dtype=torch.float64, device=env.DEVICE
            )
        else:
            for each in (model, short_range, neutral):
                each.set_case_embd(value)
        energy = short_range(coord, atype, **kwargs)["energy"]
        # Without charges the long-range model is the short-range one.
        torch.testing.assert_close(neutral(coord, atype, **kwargs)["energy"], energy)
        long_range_energy.append(model(coord, atype, **kwargs)["energy"] - energy)
    difference = (long_range_energy[1] - long_range_energy[0]).abs()
    assert torch.all(difference > 1e-6), difference


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_force_virial_hessian_match_finite_differences(
    kernel: str, descriptor: str
) -> None:
    """Force, affine-strain virial and Hessian are derivatives of the complete energy."""
    model = _model(kernel, descriptor=descriptor)
    if descriptor == "dpa4":
        # The zero-init residuals leave a bare DPA4 descriptor edge
        # independent, so only the jittered one responds to the geometry.
        model = _message_sensitive(model)
    # Atoms within the cutoff of each other make the charges depend on the
    # geometry, so the derivatives hold the response of the charges.
    rng = np.random.default_rng(3)
    coord = rng.uniform(0.0, 2.5, (1, 4, 3))
    atype = np.array([[0, 1, 0, 1]])
    coord_t, atype_t = _tensor(coord), _tensor(atype, torch.int64)
    out = model(coord_t, atype_t)

    def energy(c: np.ndarray) -> float:
        return model(_tensor(c), atype_t)["energy"].item()

    if descriptor == "dpa4":
        # A later serialization change that defeats the jittering would make
        # the bare descriptor edge independent again, and every check below
        # would pass on a geometry-independent energy.
        displaced = coord.copy()
        displaced[0, 0, 0] += 0.07
        shift = abs(energy(displaced) - float(out["energy"][0]))
        assert shift > 1e-4, shift

    h = 1e-5
    force_fd = np.zeros((4, 3))
    for i in range(4):
        for d in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[0, i, d] += h
            minus[0, i, d] -= h
            force_fd[i, d] = -(energy(plus) - energy(minus)) / (2 * h)
    np.testing.assert_allclose(
        out["force"][0].detach().cpu().numpy(), force_fd, atol=1e-8
    )

    # The virial is -dE/d(strain) at zero strain, for x -> (1 + eps) x.
    virial_fd = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            strain = np.zeros((3, 3))
            strain[a, b] = h
            plus = coord @ (np.eye(3) + strain)
            minus = coord @ (np.eye(3) - strain)
            virial_fd[a, b] = -(energy(plus) - energy(minus)) / (2 * h)
    np.testing.assert_allclose(
        out["virial"][0].detach().cpu().numpy().reshape(3, 3), virial_fd, atol=1e-8
    )

    hessian_model = copy.deepcopy(model)
    hessian_model.enable_hessian()
    hessian = hessian_model(coord_t, atype_t)["hessian"].detach().cpu().numpy()
    hessian = hessian.reshape(12, 12)
    h = 5e-6
    hessian_fd = np.zeros((12, 12))
    for k in range(12):
        plus, minus = coord.copy(), coord.copy()
        plus.reshape(-1)[k] += h
        minus.reshape(-1)[k] -= h
        f_plus = model(_tensor(plus), atype_t)["force"].detach().cpu().numpy()
        f_minus = model(_tensor(minus), atype_t)["force"].detach().cpu().numpy()
        hessian_fd[:, k] = -(f_plus - f_minus).reshape(-1) / (2 * h)
    np.testing.assert_allclose(hessian, hessian_fd, atol=1e-6)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_atomic_reductions_and_padding(kernel: str) -> None:
    """Atomic energy and virial sum to the frame values; padding atoms are inert."""
    model = _model(kernel)
    coord, atype = _batch()
    out = model(coord, atype, do_atomic_virial=True)
    torch.testing.assert_close(out["atom_energy"].sum(1), out["energy"])
    torch.testing.assert_close(out["atom_virial"].sum(1), out["virial"])
    assert out["force"][1, 3:].abs().max() == 0
    moved = coord.clone()
    moved[1, 3:] += 50.0
    moved_out = model(moved, atype)
    torch.testing.assert_close(moved_out["energy"], out["energy"], rtol=0, atol=0)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_frames_are_independent(kernel: str) -> None:
    """A frame keeps its energy and force whatever other frames are batched with it."""
    model = _model(kernel)
    coord, atype = _batch()
    batched = model(coord, atype)
    for frame, nloc in enumerate((6, 3, 5)):
        alone = model(coord[frame : frame + 1, :nloc], atype[frame : frame + 1, :nloc])
        torch.testing.assert_close(alone["energy"][0], batched["energy"][frame])
        torch.testing.assert_close(
            alone["force"][0], batched["force"][frame, :nloc], atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_ragged_matches_rectangular(kernel: str) -> None:
    """The flat ragged entry evaluates the same model as the padded one."""
    model = _model(kernel)
    coord, atype = _batch()
    padded = model(coord, atype)
    keep = atype.reshape(-1) >= 0
    ragged = model.forward_ragged(
        coord.reshape(-1, 3)[keep],
        atype.reshape(-1)[keep],
        torch.tensor([6, 3, 5], device=env.DEVICE),
    )
    torch.testing.assert_close(ragged["energy"], padded["energy"])
    torch.testing.assert_close(ragged["force"], padded["force"].reshape(-1, 3)[keep])


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_empty_and_single_atom_frames(kernel: str) -> None:
    """Frames without pairs contribute no long-range energy and stay finite."""
    model = _model(kernel)
    coord = _tensor(np.random.default_rng(5).uniform(0.0, 3.0, (3, 2, 3)))
    atype = _tensor(np.array([[0, -1], [1, 0], [-1, -1]]), torch.int64)
    out = model(coord, atype)
    assert torch.isfinite(out["energy"]).all()
    assert torch.isfinite(out["force"]).all()
    single = model(coord[:1, :1], atype[:1, :1])
    torch.testing.assert_close(single["energy"][0], out["energy"][0])


def test_permutation_and_rigid_motion_invariance() -> None:
    """The energy is invariant under atom permutation, translation and rotation."""
    model = _model("sog")
    coord, atype = _batch()
    coord, atype = coord[:1], atype[:1]
    out = model(coord, atype)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], device=env.DEVICE)
    permuted = model(coord[:, perm], atype[:, perm])
    torch.testing.assert_close(permuted["energy"], out["energy"])
    torch.testing.assert_close(permuted["force"], out["force"][:, perm])
    rotation, _ = torch.linalg.qr(
        _tensor(np.random.default_rng(13).normal(size=(3, 3)))
    )
    moved = model(coord @ rotation.T + 3.7, atype)
    torch.testing.assert_close(moved["energy"], out["energy"])
    torch.testing.assert_close(moved["force"], out["force"] @ rotation.T)


@pytest.mark.parametrize("source", ["charge_spin", "fparam"])
def test_constraint_default_matches_explicit_target(source: str) -> None:
    """An omitted frame condition takes its default for the constraint as well."""
    config = _config("les", constraint={"source": source, "fparam_index": 0})
    if source == "charge_spin":
        config["descriptor"]["add_chg_spin_ebd"] = True
        config["descriptor"]["default_chg_spin"] = [2.0, 1.0]
        explicit = {"charge_spin": _tensor(np.array([[2.0, 1.0], [2.0, 1.0]]))}
        other = {"charge_spin": _tensor(np.array([[0.0, 1.0], [0.0, 1.0]]))}
    else:
        config["fitting_net"]["numb_fparam"] = 1
        config["fitting_net"]["default_fparam"] = [2.0]
        explicit = {"fparam": _tensor(np.array([[2.0], [2.0]]))}
        other = {"fparam": _tensor(np.array([[0.0], [0.0]]))}
    model = get_model(config).to(env.DEVICE).eval()
    coord, atype = _batch()
    coord, atype = coord[:2], atype[:2]
    implicit_out = model(coord, atype)
    explicit_out = model(coord, atype, **explicit)
    torch.testing.assert_close(implicit_out["energy"], explicit_out["energy"])
    torch.testing.assert_close(implicit_out["force"], explicit_out["force"])
    other_out = model(coord, atype, **other)
    assert (other_out["energy"] - implicit_out["energy"]).abs().max() > 1e-6


@pytest.mark.parametrize("constraint", [None, NEUTRAL])
def test_pair_exclusion_removes_the_interaction(constraint: dict | None) -> None:
    """Pairs of excluded types do not interact; their atoms keep their charges."""
    config = _config("les", constraint=constraint)
    config["pair_exclude_types"] = [[0, 1]]
    model = get_model(config).to(env.DEVICE).eval()
    _set_constant_charges(model, [1.0, -1.0])
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    out = model(coord, atype)
    # Only the two type-0 atoms interact. The neutral constraint shifts the
    # charges (1, 1, -1) of the three atoms to (2/3, 2/3, -4/3).
    charge = 1.0 if constraint is None else 2.0 / 3.0
    erf = torch.erf(torch.tensor(3.2, dtype=torch.float64)).item()
    expected = COULOMB_CONSTANT * charge**2 * erf / 4.0
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-12)
    assert out["force"][0, 2].abs().max() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_les_kernel_derivatives_down_to_contact(dtype: torch.dtype) -> None:
    """The radial derivatives of LES keep the precision of the dtype near contact.

    The derivatives of erf(alpha r) / r subtract terms that agree to second
    order in alpha r, which the series of the kernel avoids; the reference
    differentiates in 40-digit arithmetic.
    """
    import mpmath

    from deepmd.pt_expt.long_range.kernel import (
        LESKernel,
    )

    alpha = 0.8
    kernel = LESKernel(alpha=alpha)
    r = torch.tensor(
        np.geomspace(1e-5, 6.0, 80), dtype=dtype, device=env.DEVICE
    ).requires_grad_(True)
    (first,) = torch.autograd.grad(kernel(r * r).sum(), r, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), r)

    def les(t: mpmath.mpf) -> mpmath.mpf:
        return mpmath.erf(alpha * t) / t

    rtol = 2e-5 if dtype == torch.float32 else 1e-11
    for order, actual in ((1, first), (2, second)):
        with mpmath.workdps(40):
            expected = np.array(
                [
                    float(mpmath.diff(les, mpmath.mpf(float(t)), order))
                    for t in r.detach().cpu()
                ]
            )
        # The second derivative changes sign near 1.2 Å, where it is the
        # difference of terms much larger than itself.
        np.testing.assert_allclose(
            actual.detach().cpu().numpy(),
            expected,
            rtol=rtol,
            atol=rtol * np.abs(expected).max(),
            err_msg=str(order),
        )

    # The curvature and its derivatives involve higher-order cancellation
    # than the scalar interaction. Check both sides of each series boundary.
    t = _tensor(np.array([0.0624, 0.0625, 0.066, 0.999, 1.0, 1.001]), dtype)
    r_sq = (t / alpha**2).requires_grad_()
    _, _, curvature = kernel.evaluate_multipole(r_sq, kernel.coefficients(r_sq))

    def radial(s: mpmath.mpf) -> mpmath.mpf:
        return les(mpmath.sqrt(s))

    with mpmath.workdps(40):
        for order in (2, 3, 4):
            if order > 2:
                (curvature,) = torch.autograd.grad(
                    curvature.sum(), r_sq, create_graph=True
                )
            expected = np.array(
                [
                    float(4 * mpmath.diff(radial, mpmath.mpf(float(s)), order))
                    for s in r_sq.detach().cpu()
                ]
            )
            np.testing.assert_allclose(
                curvature.detach().cpu().numpy(), expected, rtol=rtol, atol=rtol
            )


@pytest.mark.parametrize("kernel", ["les", "sog"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_radial_coefficients_at_contact(kernel: str, dtype: torch.dtype) -> None:
    """The Cartesian gradient and Hessian coefficients stay finite at contact."""
    interaction = _model(kernel).atomic_model.long_range.kernel
    radii = np.r_[0.0, np.geomspace(1e-5, 6.0, 80)]
    r_sq = _tensor(radii**2, dtype).requires_grad_()
    k, a, c = interaction.evaluate_multipole(r_sq, interaction.coefficients(r_sq))
    # Differentiating the scalar closed form twice in float32 loses
    # precision near the boundary of its shorter series.
    reference_sq = r_sq.detach().double().requires_grad_()
    expected = interaction(reference_sq)
    da = 2 * torch.autograd.grad(expected.sum(), reference_sq, create_graph=True)[0]
    dc = 2 * torch.autograd.grad(da.sum(), reference_sq)[0]
    rtol = 2e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(k, expected.to(dtype))
    torch.testing.assert_close(a, da.to(dtype), rtol=rtol, atol=rtol)
    torch.testing.assert_close(c, dc.to(dtype), rtol=rtol, atol=rtol)
    assert torch.isfinite(torch.autograd.grad(c.sum(), r_sq)[0]).all()


def test_owned_frames_across_domains() -> None:
    """Halo nodes are rejected on a single domain and kept across domains."""
    from deepmd.pt_expt.model.make_model import (
        check_owned_frames,
    )

    n_node = torch.tensor([5, 3], dtype=torch.int64)
    n_local = torch.tensor([4, 3], dtype=torch.int64)
    check_owned_frames(n_node, n_node.clone())
    check_owned_frames(n_node, n_local, torch.ones(1, dtype=torch.int64))
    for communicator in (None, torch.zeros(1, dtype=torch.int64)):
        with pytest.raises(ValueError, match="n_local == n_node"):
            check_owned_frames(n_node, n_local, communicator)


def test_graph_lower_rejects_halo_nodes() -> None:
    """A graph whose frames carry halo nodes is rejected, not summed without them.

    The halo nodes of a graph without communication would carry no charge and
    remove their interactions from the sum of a frame held whole.
    """
    from deepmd.pt_expt.utils.graph_builder import (
        build_neighbor_graph_for_method,
    )

    model = _model("les", constraint=None)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    graph = build_neighbor_graph_for_method(
        "dense", coord, atype, None, model.get_rcut(), None
    )
    topologies = build_topologies(
        model.atomic_model.required_topologies(),
        coord.reshape(-1, 3),
        graph.n_node,
        atype=atype.reshape(-1),
    )
    inputs = (
        atype.reshape(-1),
        graph.n_node,
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
    )

    def lower(n_local: torch.Tensor) -> dict[str, torch.Tensor]:
        return model.forward_common_lower_graph(
            inputs[0], inputs[1], n_local, *inputs[2:], topologies=topologies
        )

    lower(graph.n_node.clone())
    with pytest.raises(ValueError, match="n_local == n_node"):
        lower(graph.n_node - 1)


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
def test_linear_composition_takes_the_exclusions_of_the_composition(
    descriptor: str,
) -> None:
    """A long-range child follows the pair exclusion of its composition.

    The children of a composition share its neighbor graph and pair topology,
    so the exclusions of the composition give the child the semantics of the
    same model alone, and an exclusion of the child itself is rejected.
    """
    child = _config("les", constraint=None, descriptor=descriptor)
    child.setdefault("type", "standard")
    composition = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "weights": "sum",
        "models": [child],
        "pair_exclude_types": [[0, 1]],
    }
    model = get_model(copy.deepcopy(composition)).to(env.DEVICE).eval()
    with torch.no_grad():
        for name, parameter in model.atomic_model.named_parameters():
            if ".kernel." not in f".{name}":
                parameter.zero_()
        bias = model.atomic_model.models[0].long_range.charge_net.bias_atom_e
        bias[:, 0] = torch.as_tensor([1.0, -1.0], dtype=bias.dtype)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    # As in test_pair_exclusion_removes_the_interaction: only the two type-0
    # atoms interact.
    erf = torch.erf(torch.tensor(3.2, dtype=torch.float64)).item()
    np.testing.assert_allclose(
        model(coord, atype)["energy"].item(),
        COULOMB_CONSTANT * erf / 4.0,
        rtol=1e-12,
    )
    for key, value, error, match in (
        ("pair_exclude_types", [[0, 1]], ValueError, "from the composition"),
        ("atom_exclude_types", [1], NotImplementedError, "atom_exclude_types"),
    ):
        config = copy.deepcopy(composition)
        config.pop("pair_exclude_types")
        config["models"][0][key] = value
        with pytest.raises(error, match=match):
            get_model(config)
    config = copy.deepcopy(composition)
    config.pop("pair_exclude_types")
    config["models"][0]["descriptor"]["exclude_types"] = [[0, 1]]
    local = get_model(config)
    assert not local.atomic_model.pair_exclude_types
    assert local.atomic_model.models[0].descriptor.exclude_types
    if descriptor == "dpa4":
        bridged = get_model(
            dict(config["models"][0], type_map=["O", "H"], bridging_method="ZBL")
        )
        restored = type(bridged).deserialize(bridged.serialize())
        assert not restored.atomic_model.pair_exclude_types
        assert restored.atomic_model.models[0].descriptor.exclude_types
    # a periodic module shares its composition with no other long-range module
    periodic = copy.deepcopy(child)
    periodic["long_range"]["periodic"] = True
    for models in ([periodic, child], [periodic, periodic]):
        config = copy.deepcopy(composition)
        config.pop("pair_exclude_types")
        config["models"] = copy.deepcopy(models)
        with pytest.raises(NotImplementedError, match="serves periodic systems"):
            get_model(config)
    config["models"] = [copy.deepcopy(child), copy.deepcopy(child)]
    get_model(config)
    # a periodic module takes no pair exclusion, alone or in a composition
    config = copy.deepcopy(composition)
    config["models"] = [copy.deepcopy(periodic)]
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        get_model(config)
    config = copy.deepcopy(periodic)
    config["type"] = "standard"
    config["pair_exclude_types"] = [[0, 1]]
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        get_model(config)


@pytest.mark.parametrize("compiled", [False, True])
def test_vacuum_reference_with_long_range(compiled: bool) -> None:
    """An isolated atom keeps its reference energy; reference rows join no pair."""
    config = _config("les", constraint={"source": "charge_spin"})
    config["type_map"] = ["O", "H"]
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [0.0, 1.0]
    config["fitting_net"]["vacuum_ref"] = True
    model = get_model(config).to(env.DEVICE).eval()
    assert model.get_fitting_net().needs_vacuum_descriptor()
    rng = np.random.default_rng(11)
    coord = _tensor(rng.uniform(0.0, 2.5, (2, 4, 3)))
    atype = _tensor(np.array([[0, 1, 1, 0], [1, 0, -1, -1]]), torch.int64)
    if compiled:
        model.train()
        runner = _CompiledModel(model, _get_model_structure_key(model))
        runner.train()
        reference = model(coord, atype)
        out = runner(coord, atype)
        torch.testing.assert_close(out["energy"], reference["energy"])
        torch.testing.assert_close(out["force"], reference["force"])
        return
    out = model(coord, atype)
    for frame in range(2):
        alone = model(coord[frame : frame + 1], atype[frame : frame + 1])
        torch.testing.assert_close(alone["energy"][0], out["energy"][frame])
    # The output statistics set the bias; an atom without neighbors and in
    # its reference state then has exactly the bias of its type.
    bias = model.atomic_model.out_bias.clone()
    bias[0, :, 0] = torch.tensor([-3.0, 0.5])
    model.atomic_model.set_out_bias(bias)
    isolated = model(
        coord[:1, :1],
        atype[:1, :1],
        charge_spin=_tensor(np.array([[0.0, 3.0]])),
    )
    torch.testing.assert_close(
        isolated["energy"].reshape(()),
        torch.tensor(-3.0, dtype=torch.float64, device=env.DEVICE),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_self_label_bias_adjustment_is_invariant(kernel: str) -> None:
    """Labelling a sample with the model's own energies leaves its bias unchanged."""
    model = _model(kernel)
    with torch.no_grad():
        model.atomic_model.long_range.charge_net.bias_atom_e[:, 0] = torch.tensor(
            [0.8, -0.6]
        )
    coord, atype = _batch()
    coord, atype = coord[:1], atype[:1]
    energy = model(coord, atype)["energy"].detach().cpu().numpy()
    natoms = np.array([[6, 6, 3, 3]], dtype=np.int32)
    sample = [
        {
            "coord": coord.cpu().numpy(),
            "atype": atype.cpu().numpy(),
            "box": None,
            "natoms": natoms,
            "energy": energy.reshape(1, 1),
            "find_energy": np.float32(1.0),
        }
    ]
    bias_before = model.atomic_model.out_bias.detach().clone()
    model_change_out_bias(model, lambda: sample, "change-by-statistic")
    torch.testing.assert_close(
        model.atomic_model.out_bias, bias_before, atol=1e-10, rtol=0
    )
    after = model(coord, atype)["energy"].detach().cpu().numpy()
    np.testing.assert_allclose(after, energy, atol=1e-10)


@pytest.mark.parametrize("weights", ["sum", "mean", [0.3, 1.4]])
def test_linear_composition_combines_complete_energies(weights: object) -> None:
    """A linear composition weights the complete energy of each child.

    The second child is an ordinary model, which reads no topology.
    """
    child = _config("les")
    child["type"] = "standard"
    other = copy.deepcopy(child)
    other.pop("long_range")
    other["descriptor"]["seed"] = 31
    composition = (
        get_model(
            {
                "type": "linear_ener",
                "type_map": child["type_map"],
                "weights": weights,
                "models": [child, other],
            }
        )
        .to(env.DEVICE)
        .eval()
    )
    standalone = [_model("les"), get_model(other).to(env.DEVICE).eval()]
    for index, model in enumerate(standalone):
        model.atomic_model.load_state_dict(
            composition.atomic_model.models[index].state_dict()
        )
    coord, atype = _batch()
    out = composition(coord, atype)
    if weights == "sum":
        w = [1.0, 1.0]
    elif weights == "mean":
        w = [0.5, 0.5]
    else:
        w = weights
    energy = sum(
        ww * m(coord, atype)["energy"] for ww, m in zip(w, standalone, strict=True)
    )
    force = sum(
        ww * m(coord, atype)["force"] for ww, m in zip(w, standalone, strict=True)
    )
    torch.testing.assert_close(out["energy"], energy)
    torch.testing.assert_close(out["force"], force)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_parameter_gradients_and_freezing(kernel: str) -> None:
    """Energy and force losses reach the charge network and the kernel; frozen parts stay out.

    Every parameter of the module moves the losses, except under a constraint
    the common charge bias of the constrained channel, whose gradient
    vanishes (see test_constraint_removes_the_common_charge_bias).
    """
    coord, atype = _batch()
    for constraint in (None, NEUTRAL):
        model = _model(kernel, constraint=constraint).train()
        out = model(coord, atype)
        loss = out["energy"].square().sum() + out["force"].square().sum()
        loss.backward()
        long_range = model.atomic_model.long_range
        bias = long_range.charge_net.nets[0].layers[-1].b
        for name, parameter in long_range.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            gradient = parameter.grad
            if constraint is not None and parameter is bias:
                # Channel 0 is the constrained channel.
                gradient = gradient[..., 1:]
            if gradient.numel():
                assert gradient.abs().max() > 0, name

    config = _config(kernel)
    config["long_range"]["kernel"]["trainable"] = False
    config["long_range"]["charge_net"]["trainable"] = False
    frozen = get_model(config).to(env.DEVICE).train()
    names = [
        name
        for name, parameter in frozen.named_parameters()
        if parameter.requires_grad and "long_range" in name
    ]
    assert names == []
    frozen(coord, atype)["energy"].sum().backward()


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_constraint_removes_the_common_charge_bias(kernel: str) -> None:
    """A uniform shift of the raw charges of the constrained channel changes nothing.

    The constraint subtracts the mean shift of every frame, so the output bias
    of that channel leaves energy and force unchanged, while that of another
    channel does not.
    """
    model = _model(kernel)
    coord, atype = _batch()
    reference = model(coord, atype)
    bias = model.atomic_model.long_range.charge_net.nets[0].layers[-1].b
    for channel in range(bias.shape[-1]):
        with torch.no_grad():
            bias[..., channel] += 0.3
        out = model(coord, atype)
        with torch.no_grad():
            bias[..., channel] -= 0.3
        if channel == 0:
            torch.testing.assert_close(out["energy"], reference["energy"])
            torch.testing.assert_close(out["force"], reference["force"])
        else:
            assert (out["energy"] - reference["energy"]).abs().max() > 1e-6


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_serialization_round_trip(kernel: str) -> None:
    """The portable record and the state dict restore the same model."""
    model = _model(kernel)
    rng = np.random.default_rng(5)
    with torch.no_grad():
        for parameter in model.atomic_model.long_range.parameters():
            parameter.add_(0.01 * _tensor(rng.normal(size=tuple(parameter.shape))))
    coord, atype = _batch()
    expected = model(coord, atype)
    record = model.serialize()
    assert record["@version"] == 3
    restored = type(model).deserialize(copy.deepcopy(record)).to(env.DEVICE).eval()
    torch.testing.assert_close(restored(coord, atype)["energy"], expected["energy"])
    rebuilt = _model(kernel)
    rebuilt.load_state_dict(model.state_dict())
    torch.testing.assert_close(rebuilt(coord, atype)["force"], expected["force"])


def test_construction_is_reproducible() -> None:
    """Without a seed of its own the charge network follows the fitting seed."""
    config = _config("les")
    del config["long_range"]["charge_net"]["seed"]
    first, second = (get_model(copy.deepcopy(config)) for _ in range(2))
    for (name, a), (_, b) in zip(
        first.named_parameters(), second.named_parameters(), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)


def test_ordinary_record_keeps_version() -> None:
    """A model without a long-range module keeps its record and constructor."""
    config = _config("les")
    config.pop("long_range")
    model = get_model(config)
    record = model.serialize()
    assert record["@version"] == 2
    assert "long_range" not in record
    assert not model.atomic_model.has_long_range()


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_checkpoint_inference_matches_direct_forward(
    tmp_path, kernel: str, descriptor: str
) -> None:
    """DeepPot on a checkpoint builds the topology over the real atoms only."""
    model = _model(kernel, descriptor=descriptor)
    if descriptor == "dpa4":
        # A geometry-sensitive descriptor makes the checkpoint round trip
        # exercise the exported edge path instead of a constant read-out.
        model = _message_sensitive(model)
    checkpoint = tmp_path / f"long_range_{kernel}.pt"
    wrapper = ModelWrapper(model, model_params=_config(kernel, descriptor=descriptor))
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    coord, atype = _batch(seed=7)
    expected = model(coord, atype, do_atomic_virial=True)
    dp = DeepPot(str(checkpoint), auto_batch_size=False)
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    coord_np = coord.cpu().numpy()
    actual = dict(
        zip(
            names,
            dp.eval(coord_np, None, atype.cpu().numpy(), atomic=True, mixed_type=True),
            strict=True,
        )
    )
    for name in names:
        np.testing.assert_allclose(
            actual[name],
            expected[name].detach().cpu().numpy(),
            rtol=1e-10,
            atol=1e-10,
            err_msg=name,
        )
    coord_np[1, 3:] += 40.0
    moved = dp.eval(coord_np, None, atype.cpu().numpy(), mixed_type=True)
    np.testing.assert_allclose(moved[0], actual["energy"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("grid_mode", ["ragged", "pme"])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_checkpoint_inference_matches_direct_forward(
    tmp_path, kernel: str, grid_mode: str
) -> None:
    """DeepPot on a periodic checkpoint builds the periodic topology and matches."""
    if grid_mode == "pme":
        model = _periodic_pme_model(kernel)
        config = _config(kernel)
        config["long_range"]["periodic"] = True
        config["long_range"]["k_grid_mode"] = "pme"
    else:
        model = _periodic_model(kernel)
        config = _config(kernel)
        config["long_range"]["periodic"] = True
        config["long_range"]["k_grid_mode"] = "ragged"
    checkpoint = tmp_path / f"periodic_{kernel}_{grid_mode}.pt"
    wrapper = ModelWrapper(model, model_params=config)
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    coord, atype, box = _periodic_case()
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    expected = model(coord_t, atype_t, box=box_t, do_atomic_virial=True)
    dp = DeepPot(str(checkpoint), auto_batch_size=False)
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    actual = dict(
        zip(
            names,
            dp.eval(
                coord,
                box,
                atype,
                atomic=True,
                mixed_type=True,
            ),
            strict=True,
        )
    )
    for name in names:
        np.testing.assert_allclose(
            actual[name],
            expected[name].detach().cpu().numpy(),
            rtol=1e-9,
            atol=1e-9,
            err_msg=name,
        )


@pytest.mark.parametrize(
    ("kernel", "source", "suffix", "atomic"),
    [
        ("les", "neutral", ".pt2", False),
        ("sog", "neutral", ".pte", False),
        ("les", "fparam", ".pte", False),
        ("les", "neutral", ".pte", True),
    ],
)
def test_frozen_model_matches_direct_forward(
    tmp_path, kernel: str, source: str, suffix: str, atomic: bool
) -> None:
    """A frozen model reads the pair topology as named inputs of any length.

    With ``atomic``, the model reads atomic parameters, which reach the charge
    network, and excludes the pairs of two types, which the deployed pair
    topology omits.
    """
    config = _config(kernel, constraint={"source": source, "fparam_index": 0})
    frame = {}
    if source == "fparam":
        config["fitting_net"]["numb_fparam"] = 1
        frame["fparam"] = np.array([[1.0], [-0.5], [2.0]])
    if atomic:
        config["fitting_net"]["numb_aparam"] = 1
        config["pair_exclude_types"] = [[0, 1]]
    model = get_model(config).to(env.DEVICE).eval()
    frozen = tmp_path / f"long_range_{kernel}{suffix}"
    deserialize_to_file(
        str(frozen),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind="graph",
    )
    dp = DeepPot(str(frozen), auto_batch_size=False)
    assert dp.deep_eval.metadata["topologies"] == ["all_pairs"]
    # The archive reports its lower and its per-atom virial, which
    # change-bias carries over.
    recorded = serialize_from_file(str(frozen))
    assert recorded["lower_input_kind"] == "graph"
    assert recorded["do_atomic_virial"]
    if suffix == ".pte":
        # The pair topology follows the thirteen inputs of the graph lower.
        signature = torch.export.load(str(frozen)).graph_signature
        assert len(signature.user_inputs) == 13 + 3
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    for seed, nloc in ((7, 6), (8, 4)):
        coord, atype = _batch(seed=seed)
        coord, atype = coord[:, :nloc], atype[:, :nloc]
        if atomic:
            rng = np.random.default_rng(seed)
            frame["aparam"] = rng.uniform(-1.0, 1.0, (*atype.shape, 1))
        expected = model(
            coord,
            atype,
            do_atomic_virial=True,
            **{key: _tensor(value) for key, value in frame.items()},
        )
        actual = dp.eval(
            coord.cpu().numpy(),
            None,
            atype.cpu().numpy(),
            atomic=True,
            mixed_type=True,
            **frame,
        )
        for name, value in zip(names, actual, strict=True):
            np.testing.assert_allclose(
                value,
                expected[name].detach().cpu().numpy().reshape(value.shape),
                rtol=1e-10,
                atol=1e-10,
                err_msg=name,
            )


@pytest.mark.parametrize(
    ("kernel", "source"), [("les", None), ("les", "neutral"), ("sog", "charge_spin")]
)
def test_coordinate_evaluation_matches_pair_graph(
    kernel: str, source: str | None
) -> None:
    """The evaluation from node positions matches the pair-graph evaluation.

    It returns the atomic energy, the derivative of the energy with respect to
    the descriptor through the constrained charges, and the force at a fixed
    descriptor, all of which the pair graph yields by automatic
    differentiation. Two frames, an uncharged node and trailing padding nodes
    exercise the frame sums of the constraint.
    """
    from deepmd.pt_expt.kernels.long_range import (
        op_available,
    )

    if not op_available():
        pytest.skip("the long-range operator is not available")
    config = _config(kernel, constraint=None if source is None else {"source": source})
    if source == "charge_spin":
        config["descriptor"]["add_chg_spin_ebd"] = True
    long_range = get_model(config).atomic_model.long_range.eval()
    if source == "charge_spin":
        long_range.fold_charge_state([2.0, 1.0])
    rng = np.random.default_rng(7)
    n_node = torch.tensor([9, 6], device=env.DEVICE)
    node_mask = torch.ones(17, dtype=torch.bool, device=env.DEVICE)
    node_mask[4] = False
    node_mask[15:] = False
    coord = _tensor(rng.uniform(0.0, 6.0, (17, 3)))
    descriptor = _tensor(rng.normal(size=(17, long_range.charge_net.dim_descrpt)))
    atype = _tensor(rng.integers(0, 2, 17), torch.int64)

    atom_energy, descriptor_gradient, force, _, _ = long_range.energy_force_from_coord(
        descriptor, atype, node_mask, n_node, coord
    )

    leaf_descriptor = descriptor.clone().requires_grad_(True)
    leaf_coord = coord.clone().requires_grad_(True)
    pairs = build_pair_graph(leaf_coord, n_node, atype, node_mask)
    expected = long_range.call_graph(
        leaf_descriptor, atype, node_mask, n_node, {ALL_PAIRS: pairs}
    )
    expected_descriptor_gradient, expected_coord_gradient = torch.autograd.grad(
        expected.sum(), (leaf_descriptor, leaf_coord)
    )
    for actual, target in (
        (atom_energy, expected),
        (descriptor_gradient, expected_descriptor_gradient),
        (force, -expected_coord_gradient),
    ):
        target = target.detach()
        scale = target.abs().max().item()
        assert scale > 0.0
        np.testing.assert_allclose(
            actual.detach().to(torch.float64).cpu().numpy(),
            target.cpu().numpy(),
            rtol=0.0,
            atol=2e-5 * scale,
        )


@pytest.mark.parametrize(
    ("kernel", "source"), [("les", "charge_spin"), ("sog", "neutral")]
)
def test_compressed_frozen_model_matches_uncompressed(
    tmp_path, kernel: str, source: str
) -> None:
    """A compressed model keeps its long-range module through the freeze.

    On a CUDA device the freeze selects the compact canonical lower, whose
    long-range operator reads the positions of the atoms; on the CPU the
    graph lower reads the pair lists. A constraint that reads the total
    charge from the charge state is folded with the descriptor and follows
    the state the deployment serves. Both match the uncompressed model.
    """
    config = _config(kernel, constraint={"source": source})
    config["descriptor"].update(n_radial=8, precision="float32")
    if source == "charge_spin":
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    config["fitting_net"].update(
        neuron=[32, 32], activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"]["charge_net"] = {"neuron": [16, 16], "seed": 23}
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    reference = copy.deepcopy(model)
    model.atomic_model.enable_compression(0.5)
    frozen = tmp_path / f"long_range_compressed_{kernel}.pt2"
    deserialize_to_file(
        str(frozen),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind="auto",
    )
    dp = DeepPot(str(frozen), auto_batch_size=False)
    expected_lower = "dpa_canonical" if env.DEVICE.type == "cuda" else "graph"
    assert dp.deep_eval.metadata["lower_input_kind"] == expected_lower
    if expected_lower == "dpa_canonical":
        # The fused long-range operator serves the charge network of one
        # channel and reads the source CSR for the per-atom virial alone; the
        # composition of operators that serves three channels reads it always.
        assert dp.deep_eval.metadata["canonical_requires_source_csr"] == (
            CHANNELS[kernel] > 1
        )
    rng = np.random.default_rng(3)
    coord = rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0
    atype = rng.integers(0, 2, (1, 40))
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    # The tables of the compressed descriptor approximate its networks. On the
    # graph lower the charges of this model amplify that error at a charged
    # state, to about 1e-4 of the scale at [1, 2]; the compact canonical lower
    # stays within a few 1e-6.
    tolerance = 2e-5 if expected_lower == "dpa_canonical" else 5e-4
    states = [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]] if source == "charge_spin" else [None]
    for state in states:
        condition = {} if state is None else {"charge_spin": np.array([state])}
        expected = reference(
            _tensor(coord),
            _tensor(atype, torch.int64),
            do_atomic_virial=True,
            **{key: _tensor(value) for key, value in condition.items()},
        )
        actual = dp.eval(coord, None, atype, atomic=True, **condition)
        for name, value in zip(names, actual, strict=True):
            target = expected[name].detach().cpu().numpy().reshape(value.shape)
            scale = np.abs(target).max()
            assert np.abs(value - target).max() <= tolerance * scale + 1e-5, (
                name,
                state,
            )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_compressed_bridged_model_matches_uncompressed(tmp_path, kernel: str) -> None:
    """A bridged long-range model keeps both terms through the freeze.

    On a CUDA device the fused long-range operator adds the analytical pair
    term in the same edge scan, and a charge network of one channel takes it;
    the other modules deploy on the graph lower. Both match the uncompressed
    composition.
    """
    config = _bridged_config(kernel)
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[32, 32], activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"]["charge_net"] = {"neuron": [16, 16], "seed": 23}
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    reference = copy.deepcopy(model)
    model.atomic_model.enable_compression(0.5)
    frozen = tmp_path / f"bridged_long_range_compressed_{kernel}.pt2"
    deserialize_to_file(
        str(frozen),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind="auto",
    )
    dp = DeepPot(str(frozen), auto_batch_size=False)
    fused = env.DEVICE.type == "cuda" and CHANNELS[kernel] == 1
    expected_lower = "dpa_canonical" if fused else "graph"
    assert dp.deep_eval.metadata["lower_input_kind"] == expected_lower
    rng = np.random.default_rng(3)
    coord = rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0
    atype = rng.integers(0, 2, (1, 40))
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    # The tables of the compressed descriptor approximate its networks; the
    # analytical term reads no table and adds the same energy either way.
    tolerance = 2e-5 if fused else 5e-4
    expected = reference(
        _tensor(coord), _tensor(atype, torch.int64), do_atomic_virial=True
    )
    actual = dp.eval(coord, None, atype, atomic=True)
    for name, value in zip(names, actual, strict=True):
        target = expected[name].detach().cpu().numpy().reshape(value.shape)
        scale = np.abs(target).max()
        assert np.abs(value - target).max() <= tolerance * scale + 1e-5, name


def _two_block_config(
    kernel: str,
    periodic: bool,
    width: int = 32,
    charge: tuple[int, ...] = (16, 16),
    bridged: bool = False,
) -> dict:
    """Return a compressible model of two blocks whose long-range module the fused operator serves.

    The second block reads a cutoff below that of the first, and the charge
    network has one channel, which the fused fitting kernels reproduce. The
    energy fitting has two hidden layers of ``width`` and the charge network
    the hidden layers ``charge``. A bridged model takes real element symbols
    for the analytical pair term.
    """
    config = _config(kernel, constraint=NEUTRAL if kernel == "les" else None)
    if bridged:
        config["type_map"] = ["O", "H"]
        config["bridging_method"] = "ZBL"
    config["descriptor"].update(
        channels=32, n_radial=8, precision="float32", n_blocks=2, rcut=[3.0, 2.5]
    )
    config["fitting_net"].update(
        neuron=[width, width], activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"].update(
        channels=1,
        charge_net={"neuron": list(charge), "seed": 23},
        periodic=periodic,
    )
    if kernel == "sog":
        config["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 4}
    return config


def _perturbed_model(config: dict) -> torch.nn.Module:
    """Build the model of ``config`` with every parameter moved off its initial value."""
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    return model


@pytest.mark.parametrize("bridged", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_compressed_further_blocks_with_long_range_match_uncompressed(
    tmp_path, kernel: str, periodic: bool, bridged: bool
) -> None:
    """A compressed model of two blocks keeps its long-range module through the freeze.

    On a CUDA device the freeze selects the compact canonical lower, whose
    fused long-range operator evaluates the further block between the first
    block and the charges; on the CPU the graph lower evaluates the equations
    of the descriptor. Both match the uncompressed model on a cluster and, for
    a periodic module, on the mesh of a periodic frame. A bridged model adds
    the analytical pair term in the same backward as the descriptor, in every
    block layout.
    """
    if periodic and env.DEVICE.type != "cuda" and not mesh_freeze_supported():
        pytest.skip(f"torch {torch.__version__} cannot package the mesh evaluation")
    config = _two_block_config(kernel, periodic, bridged=bridged)
    model = _perturbed_model(config)
    reference = copy.deepcopy(model)
    if periodic:
        reference.atomic_model.fused_decomposition()[0].long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    frozen = tmp_path / f"two_block_long_range_{kernel}_{bridged}.pt2"
    deserialize_to_file(
        str(frozen),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind="auto",
    )
    dp = DeepPot(str(frozen), auto_batch_size=False)
    expected_lower = "dpa_canonical" if env.DEVICE.type == "cuda" else "graph"
    assert dp.deep_eval.metadata["lower_input_kind"] == expected_lower
    rng = np.random.default_rng(3)
    atype = rng.integers(0, 2, (1, 40))
    frames = [(rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0, None)]
    if periodic:
        box = np.array([[[12.0, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]])
        frames.append((rng.uniform(0.0, 1.0, (1, 40, 3)) @ box[0], box))
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    for coord, cell in frames:
        expected = reference(
            _tensor(coord),
            _tensor(atype, torch.int64),
            box=None if cell is None else _tensor(cell),
            do_atomic_virial=True,
        )
        actual = dp.eval(coord, cell, atype, atomic=True)
        atom_energy = expected["atom_energy"].detach().cpu().numpy()
        for name, value in zip(names, actual, strict=True):
            target = expected[name].detach().cpu().numpy().reshape(value.shape)
            # The energy of a frame sums atomic energies, whose long-range
            # parts may cancel between atoms of either sign, so its error is
            # bounded by their relative error times the sum of their
            # magnitudes, which equals the magnitude of the sum when they share
            # a sign.
            scale = (
                np.abs(atom_energy).sum() if name == "energy" else np.abs(target).max()
            )
            # The tables of the compressed descriptor approximate its
            # networks, to a few 1e-6 of the scale of every output.
            assert np.abs(value - target).max() <= 2e-5 * scale + 1e-5, (
                name,
                cell is None,
                np.abs(value - target).max(),
                scale,
            )


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical path is CUDA only"
)
def test_compressed_further_blocks_need_the_fused_long_range_operator(
    tmp_path,
) -> None:
    """A compressed model of two blocks with a charge network of three channels is refused.

    The fused long-range operator evaluates the further blocks with a charge
    network of one channel; the composition of operators that serves a
    network of three channels evaluates one block, so the deployment of such
    a model on the CUDA backend stops with a diagnostic instead of falling
    back to the uncompressed equations of a generic lower. The model differs
    from one that the fused operator serves in its channel count alone.
    """
    config = _two_block_config("sog", periodic=False)
    config["long_range"]["channels"] = 3
    model = get_model(config).to(env.DEVICE).eval()
    model.atomic_model.enable_compression(0.5)
    with pytest.raises(ValueError, match="fused long-range operator"):
        deserialize_to_file(
            str(tmp_path / "two_block_three_channels.pt2"),
            {"model": model.serialize(), "model_def_script": config},
            lower_kind="auto",
        )


@pytest.mark.parametrize(
    ("case", "refused"),
    [("one_channel", False), ("three_channels", True), ("charge_state", False)],
)
def test_a_freeze_judges_a_long_range_model_as_compressed(
    monkeypatch, case: str, refused: bool
) -> None:
    """A freeze judges a model of two blocks with a long-range module as its compression leaves it.

    The judgment before compression, from which the automatic freeze of the
    ASE calculator decides whether to compress, is that of the compressed
    model: a charge network of three channels is refused in both, and a
    constraint that reads the charge state of each frame is served, since the
    compression of the model folds that state. The judgment reads the
    configuration and the operators of the library, so the test targets CUDA
    with the operators present on any device.
    """
    monkeypatch.setattr(dpa4c_canonical, "backend_device_type", lambda: "cuda")
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    monkeypatch.setattr(long_range_kernels, "op_available", lambda: True)
    config = _two_block_config(
        "sog" if case == "three_channels" else "les", periodic=False
    )
    if case == "three_channels":
        config["long_range"]["channels"] = 3
    elif case == "charge_state":
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
        config["long_range"]["charge_constraint"] = {"source": "charge_spin"}
    model = get_model(config).to("cpu").eval()
    before = compressed_export_unsupported_reason(model)
    model.atomic_model.enable_compression(0.5)
    after = resolve_canonical_lower(model)
    assert (
        (before is not None) == (after.status is CanonicalStatus.REJECTED) == refused
    ), (before, after)


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical lower is CUDA only"
)
@pytest.mark.parametrize("layout", ["per_layer", "fused"])
@pytest.mark.parametrize("tile", [0, 16])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_further_blocks_with_long_range_read_halo_rows(
    monkeypatch, kernel: str, tile: int, layout: str
) -> None:
    """A node set with halo rows evaluates a model of two blocks and its long range like the folded frame.

    The owned atoms of a periodic frame keep complete rows, and every periodic
    image within the cutoff of an owned atom becomes a halo row without edges
    and without charge, which one self swap of the border plan refreshes from
    its owner before every further block. The fused long-range operator
    evaluates the owned rows, their charges and the mesh sum of the cell, in
    one run or in runs of 16 rows, whose descriptor rows the charges read
    together, with both networks on the per-layer kernels or on the fused
    network (``FUSED_LAYOUTS``); the forces and the per-atom virials of the
    halo rows, folded onto their owners, and every other output match those
    of the folded frame evaluated in one run, in which every edge leads from
    the owner itself.
    """
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
        attach_edge_csr,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        BorderPlan,
        canonical_graph_from_neighbor_graph,
    )

    shape = FUSED_LAYOUTS[layout]
    model = _perturbed_model(
        _two_block_config(
            kernel, periodic=True, width=shape["width"], charge=shape["charge"]
        )
    )
    model.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    owned, side = 40, 8.0
    # The rules of the fitting routes take the network of the layout on every
    # run of the owned rows; a device on which they send the runs of the fused
    # layout to the per-layer kernels has no fused network to evaluate.
    runs = {owned} if tile == 0 else {tile, owned % tile or tile}
    routes = [
        int(
            torch.ops.deepmd.graph_fitting_route_rule(
                fitting_operator_arguments(network).weights, n
            )
        )
        for network in (
            model.atomic_model.fitting_net,
            model.atomic_model.long_range.charge_net,
        )
        for n in runs
    ]
    if layout == "fused" and -1 in routes:
        pytest.skip("the fitting rules take the per-layer kernels on this device")
    assert all((route == -1) == (layout == "per_layer") for route in routes), routes
    rng = np.random.default_rng(11)
    local = rng.uniform(0.0, side, (owned, 3))
    atype = rng.integers(0, 2, owned)
    cell = np.eye(3) * side
    atype_t, graph, coord_t, box_t = _canonical_inputs(
        model, local[None], atype[None], cell[None]
    )

    def evaluate(graph, atype_t, coord_t, **border) -> dict[str, torch.Tensor]:
        return model.forward_lower_canonical_graph(
            atype_t,
            graph.n_node,
            graph.n_local,
            graph.source,
            graph.edge_vec,
            graph.destination_row_ptr,
            graph.source_row_ptr,
            graph.source_order,
            do_atomic_virial=True,
            coord=coord_t,
            box=box_t,
            **border,
        )

    monkeypatch.setenv("DP_NODE_TILE", "0")
    expected = evaluate(graph, atype_t, coord_t)
    monkeypatch.setenv("DP_NODE_TILE", str(tile))

    # The node set: the owned atoms, then their images within the cutoff of
    # the first block of an owned atom, as halo rows.
    rcut = model.get_rcut()
    points = _tensor(local)
    shifts = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0])] * 3)
    shifts = side * shifts[shifts.abs().sum(-1) > 0].to(points)
    images = (points[None] + shifts[:, None]).reshape(-1, 3)
    near = (
        torch.cdist(images, points, compute_mode="donot_use_mm_for_euclid_dist")
        .amin(-1)
        .lt(rcut)
    )
    points = torch.cat((points, images[near]))
    local_index = torch.arange(owned, device=env.DEVICE)
    owner = torch.cat((local_index, local_index.repeat(shifts.shape[0])[near]))
    distance = torch.cdist(
        points[:owned], points, compute_mode="donot_use_mm_for_euclid_dist"
    )
    destination, source = torch.nonzero(
        (distance < rcut) & (distance > 1e-8), as_tuple=True
    )
    node_count = points.shape[0]
    halo_graph = canonical_graph_from_neighbor_graph(
        attach_edge_csr(
            NeighborGraph(
                n_node=torch.tensor([node_count], device=env.DEVICE),
                edge_index=torch.stack((source, destination)),
                edge_vec=(points[source] - points[destination]).to(torch.float32),
                edge_mask=torch.ones(
                    source.shape[0], dtype=torch.bool, device=env.DEVICE
                ),
                n_local=torch.tensor([owned], device=env.DEVICE),
            ),
            node_count,
            canonicalize=True,
        )
    )
    halo = node_count - owned
    plan = BorderPlan(
        send_nodes=owner[owned:].to(torch.int32).contiguous(),
        swaps=torch.tensor([[0, 0, halo, halo, owned]], dtype=torch.int32),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    actual = evaluate(
        halo_graph,
        atype_t[owner],
        points,
        communicator=plan.communicator,
        halo_send=plan.send_nodes,
        halo_swaps=plan.swaps,
    )
    folded = {
        "energy": actual["energy"],
        "virial": actual["virial"],
        "atom_energy": actual["atom_energy"][:owned],
        "force": actual["force"]
        .new_zeros(owned, 3)
        .index_add_(0, owner, actual["force"]),
        "atom_virial": actual["atom_virial"]
        .new_zeros(owned, 3, 3)
        .index_add_(0, owner, actual["atom_virial"].reshape(-1, 3, 3)),
    }
    for key, value in folded.items():
        # Both evaluate in float32 and sum the halo rows in another order.
        reference = expected[key].detach().to(torch.float64).reshape(value.shape)
        error = (value.detach().to(torch.float64) - reference).abs().max()
        scale = reference.abs().max()
        assert error <= 1e-5 * scale + 1e-6, (key, error.item(), scale.item())


@pytest.mark.parametrize("kernel", ["les", "sog"])
@REQUIRES_SUPPORTED_COMPILE
def test_compiled_matches_eager(kernel: str) -> None:
    """The compiled graph lower evaluates the complete model, train and eval.

    In training the gradient of an energy and force loss, whose force part is
    a second-order derivative of the energy, reaches the long-range
    parameters as in eager execution.
    """
    model = _model(kernel)
    coord, atype = _batch()
    parameters = list(model.atomic_model.long_range.parameters())

    def loss(out: dict) -> torch.Tensor:
        return out["energy"].square().sum() + out["force"].square().sum()

    for training in (True, False):
        model.train(training)
        compiled = _CompiledModel(
            model, _get_model_structure_key(model), compile_eval=True
        )
        compiled.train(training)
        reference = model(coord, atype)
        result = compiled(coord, atype)
        assert compiled._compiled_lower_by_mode, "the compiled graph was not used"
        torch.testing.assert_close(result["energy"], reference["energy"])
        torch.testing.assert_close(result["force"], reference["force"])
        torch.testing.assert_close(result["virial"], reference["virial"])
        if training:
            expected = torch.autograd.grad(loss(reference), parameters)
            actual = torch.autograd.grad(loss(result), parameters)
            for expected_grad, actual_grad in zip(expected, actual, strict=True):
                torch.testing.assert_close(actual_grad, expected_grad)


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_long_range_partial_derivatives() -> None:
    """One graph differentiates the live parameters and all node features across sizes."""
    from deepmd.pt_expt.model.batch_graph import (
        build_batch_graph,
    )
    from deepmd.pt_expt.model.edge_transform_output import (
        releaf_topologies,
    )
    from deepmd.pt_expt.train.long_range import (
        CompiledLongRange,
        prepare_long_range,
    )

    model = _model("sog").train()
    learned = model.atomic_model
    parameters = tuple(learned.long_range.parameters())
    compiler = CompiledLongRange(model)
    coord, atype = _batch()
    for positions in (coord[:1], coord):
        size = positions.shape[0]
        graph, types, index = build_batch_graph(
            model, "dense", positions, atype[:size], None, None
        )
        topology = learned.build_topologies(
            positions.reshape(-1, 3)[index], graph.n_node, None, atype=types
        )
        batch = prepare_long_range(
            learned,
            graph,
            types,
            types >= 0,
            None,
            None,
            None,
            releaf_topologies(topology),
        )
        rng = np.random.default_rng(size)
        descriptor = learned.descriptor
        invariant = _tensor(
            rng.normal(size=(types.numel(), descriptor.get_dim_out()))
        ).requires_grad_()
        args = (
            invariant,
            None,
            *(p.detach().requires_grad_() for p in batch.parameters),
        )
        expected = batch.evaluate(*args)
        with compiler.activate():
            actual = batch.evaluate(*args)
        torch.testing.assert_close(actual, expected)
        assert expected.l1 is None
        leaves = tuple(x for x in args if x is not None)
        outputs = tuple(x for x in expected if x is not None)
        compiled = tuple(x for x in actual if x is not None)
        seeds = tuple(_tensor(rng.normal(size=x.shape)) for x in outputs)
        torch.testing.assert_close(
            torch.autograd.grad(compiled, leaves, seeds),
            torch.autograd.grad(outputs, leaves, seeds),
        )
        assert all(
            p is q
            for p, q in zip(parameters, learned.long_range.parameters(), strict=True)
        )
        with torch.no_grad():
            parameters[0].add_(0.1)
    assert len(compiler._graphs) == 1


def test_unsupported_combinations_fail() -> None:
    """Unsupported inputs, routes, combinations and descriptors are rejected."""
    model = _model("les")
    coord, atype = _batch()
    box = 10.0 * torch.eye(3, dtype=torch.float64, device=env.DEVICE).reshape(1, 9)
    with pytest.raises(NotImplementedError, match="non-periodic"):
        model(coord[:1], atype[:1], box=box)
    nlist = torch.full((1, 6, 4), -1, dtype=torch.int64, device=env.DEVICE)
    with pytest.raises(NotImplementedError, match="NeighborGraph"):
        model.atomic_model.forward_atomic(coord[:1], atype[:1], nlist)
    config = _config("les")
    config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    with pytest.raises(NotImplementedError):
        get_model(config)
    config = _config("les")
    config["use_srtab"] = "table.txt"
    config["sw_rmin"], config["sw_rmax"] = 0.5, 1.0
    with pytest.raises(NotImplementedError, match="ZBL"):
        get_model(config)
    config = _config("les")
    config["atom_exclude_types"] = [1]
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        get_model(config)
    child = _config("les")
    child["type"] = "standard"
    with pytest.raises(NotImplementedError, match="atom_exclude_types"):
        get_model(
            {
                "type": "linear_ener",
                "type_map": child["type_map"],
                "weights": "sum",
                "models": [child],
                "atom_exclude_types": [1],
            }
        )
    config = _config("les")
    config["descriptor"] = {
        "type": "se_e2_a",
        "rcut": 3.0,
        "rcut_smth": 2.0,
        "sel": [8, 8],
    }
    with pytest.raises(NotImplementedError, match="DPA4 and DPA4C"):
        get_model(config)


def test_compressing_the_descriptor_alone_is_rejected() -> None:
    """A folded descriptor and a constraint reading the condition are rejected."""
    config = _config("les", constraint={"source": "charge_spin"})
    config["descriptor"].update(
        n_radial=8,
        precision="float32",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    config["fitting_net"]["precision"] = "float32"
    model = get_model(config).to(env.DEVICE).eval()
    model.atomic_model.descriptor.enable_compression(0.5)
    coord, atype = _batch()
    with pytest.raises(ValueError, match="folds the charge/spin condition"):
        model(coord[:1], atype[:1])


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_dpmodel_reference_matches(kernel: str) -> None:
    """The dpmodel reference evaluates the same energy from the portable record."""
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP

    model = _model(kernel)
    coord, atype = _batch()
    expected = model(coord, atype)
    reference = BaseModelDP.deserialize(model.serialize())
    ret = reference.call_common(
        coord.cpu().numpy(), atype.cpu().numpy(), neighbor_graph_method="dense"
    )
    np.testing.assert_allclose(
        ret["energy_redu"].reshape(-1),
        expected["energy"].detach().cpu().numpy().reshape(-1),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        ret["energy"].reshape(3, 6),
        expected["atom_energy"].detach().cpu().numpy().reshape(3, 6),
        rtol=1e-12,
        atol=1e-12,
    )


def test_pair_graph_skips_padding() -> None:
    """The pair topology joins real atoms of one frame only and ends in masked guards."""
    coord = torch.arange(15, dtype=torch.float64).reshape(5, 3)
    pairs = build_pair_graph(
        coord,
        torch.tensor([3, 2]),
        torch.tensor([0, -1, 1, 0, 1]),
        torch.tensor([True, False, True, True, True]),
    )
    real = pairs.index[:, pairs.mask]
    assert real.tolist() == [[0, 3], [2, 4]]
    assert (~pairs.mask).sum() == 2


# ---------------------------------------------------------------------------
# Periodic (k-space) evaluation
# ---------------------------------------------------------------------------


def _periodic_model(kernel: str, **kwargs: object) -> torch.nn.Module:
    """A periodic model over the explicit wave numbers of every frame, ``kspace_tolerance`` in ``kwargs``."""
    long_range = {
        key: kwargs.pop(key) for key in ("kspace_tolerance",) if key in kwargs
    }
    config = _config(kernel, **kwargs)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = "ragged"
    config["long_range"].update(long_range)
    return get_model(config).to(env.DEVICE).eval()


def _periodic_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A compact cluster (all atoms within rcut of each other) in a large triclinic cell."""
    box = np.array([[9.0, 0.4, 0.0], [0.0, 8.5, 0.3], [0.0, 0.0, 9.5]])
    rng = np.random.default_rng(7)
    coord = 3.0 + rng.uniform(0.0, 1.4, (6, 3))
    atype = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
    return coord[None], atype[None], box[None]


def _kspace_reference(
    coord: np.ndarray,
    charge: np.ndarray,
    box: np.ndarray,
    kernel: str,
    tolerance: float = 1e-8,
) -> float:
    """Independent k-space evaluation of the periodic long-range energy, in eV.

    E = k_e [ 1/(2V) sum_{k != 0} K_hat(k) |rho(k)|^2 - K(0)/2 sum_i |q_i|^2 ],
    truncated where the weight of the slowest-decaying mode falls below
    ``tolerance``, the ``kspace_tolerance`` of the module.
    """
    rec = 2.0 * np.pi * np.linalg.inv(box)  # columns g_d: k(n) = rec @ n
    if kernel == "les":
        k_max = 2.0 * 0.8 * np.sqrt(np.log(1.0 / tolerance))
    else:
        k_max = np.sqrt(2.0 * np.log(1.0 / tolerance)) / 0.8
    n_d = np.ceil(k_max * np.linalg.norm(box, axis=1) / (2 * np.pi)).astype(int)
    grids = np.meshgrid(
        *[np.arange(-n, n + 1, dtype=float) for n in n_d], indexing="ij"
    )
    n_all = np.stack(grids, axis=-1).reshape(-1, 3)
    k = n_all @ rec.T
    k2 = np.sum(k * k, axis=-1)
    keep = (k2 > 0) & (k2 <= k_max * k_max)
    k, k2 = k[keep], k2[keep]
    phase = k @ coord.T  # (nk, N)
    rho = (np.cos(phase) + 1j * np.sin(phase)) @ charge  # (nk, C)
    s_sq = np.abs(rho) ** 2
    s_sq = s_sq.sum(axis=-1)
    if kernel == "les":
        k_hat = 4.0 * np.pi * np.exp(-k2 / (4.0 * 0.8**2)) / k2
        k0 = 2.0 * 0.8 / np.sqrt(np.pi)
    else:
        amplitude = np.array([0.7, -0.2, 0.1])
        width = np.array([0.8, 1.7, 3.2])
        k_hat = np.sum(
            amplitude[None, :]
            * (2.0 * np.pi) ** 1.5
            * width[None, :] ** 3
            * np.exp(-0.5 * k2[:, None] * width[None, :] ** 2),
            axis=-1,
        )
        k0 = amplitude.sum()
    volume = abs(np.linalg.det(box))
    return float(
        COULOMB_CONSTANT
        * ((k_hat * s_sq).sum() / (2 * volume) - 0.5 * k0 * (charge * charge).sum())
    )


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
@pytest.mark.parametrize("tolerance", [None, 1e-4])
@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_energy_matches_kspace_reference(
    kernel: str, tolerance: float | None, descriptor: str
) -> None:
    """With fixed charges the periodic energy is the documented k-space sum.

    The sum ends at the wave number of ``kspace_tolerance``, the default or a
    configured one.
    """
    options = {} if tolerance is None else {"kspace_tolerance": tolerance}
    model = _periodic_model(kernel, constraint=None, descriptor=descriptor, **options)
    _set_constant_charges(model, [1.0, -0.5])
    coord, atype, box = _periodic_case()
    out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    charge = np.zeros((6, CHANNELS[kernel]))
    charge[:, 0] = [1.0, -0.5, 1.0, -0.5, -0.5, 1.0]
    expected = _kspace_reference(coord[0], charge, box[0], kernel, tolerance or 1e-8)
    if tolerance is not None:
        # The configured truncation differs measurably from the default one.
        default = _kspace_reference(coord[0], charge, box[0], kernel)
        assert abs(expected - default) > 1e-6, (expected, default)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        out["atom_energy"].sum().item(), expected, rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_force_virial_hessian_match_finite_differences(kernel: str) -> None:
    """Force, strain virial and Hessian derive from the complete periodic energy."""
    model = _periodic_model(kernel)
    coord, atype, box = _periodic_case()
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    out = model(coord_t, atype_t, box=box_t)

    def energy(c: np.ndarray, b: np.ndarray) -> float:
        return model(_tensor(c), atype_t, box=_tensor(b))["energy"].item()

    h = 1e-5
    force_fd = np.zeros((6, 3))
    for i in range(6):
        for d in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[0, i, d] += h
            minus[0, i, d] -= h
            force_fd[i, d] = -(energy(plus, box) - energy(minus, box)) / (2 * h)
    np.testing.assert_allclose(
        out["force"][0].detach().cpu().numpy(), force_fd, atol=1e-6
    )

    # The virial is -dE/d(strain) at zero strain, for r -> (I + eps) r and
    # B -> B (I + eps)^T (the strain family of the k-space strain leaf).
    virial_fd = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            strain = np.zeros((3, 3))
            strain[a, b] = h
            plus = coord @ (np.eye(3) + strain).T
            minus = coord @ (np.eye(3) - strain).T
            box_plus = box @ (np.eye(3) + strain).T
            box_minus = box @ (np.eye(3) - strain).T
            virial_fd[a, b] = -(energy(plus, box_plus) - energy(minus, box_minus)) / (
                2 * h
            )
    np.testing.assert_allclose(
        out["virial"][0].detach().cpu().numpy().reshape(3, 3), virial_fd, atol=1e-5
    )

    hessian_model = _periodic_model(kernel)
    hessian_model.load_state_dict(model.state_dict())
    hessian_model.enable_hessian()
    hessian = (
        hessian_model(coord_t, atype_t, box=box_t)["hessian"].detach().cpu().numpy()
    )
    hessian = hessian.reshape(18, 18)
    hessian_fd = np.zeros((18, 18))
    for kk in range(18):
        plus, minus = coord.copy(), coord.copy()
        plus.reshape(-1)[kk] += h
        minus.reshape(-1)[kk] -= h
        f_plus = (
            model(_tensor(plus), atype_t, box=box_t)["force"].detach().cpu().numpy()
        )
        f_minus = (
            model(_tensor(minus), atype_t, box=box_t)["force"].detach().cpu().numpy()
        )
        hessian_fd[:, kk] = -(f_plus - f_minus).reshape(-1) / (2 * h)
    np.testing.assert_allclose(hessian, hessian_fd, atol=1e-4)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)


@pytest.mark.parametrize("grid_mode", ["ragged", "pme"])
def test_trace_samples_give_every_axis_its_own_length(grid_mode: str) -> None:
    """No two dynamic axes of the trace-time topologies share a length, nor take 2 or 3."""
    from deepmd.pt_expt.utils.serialization import (
        build_synthetic_topologies,
    )

    model = (
        _periodic_model("les") if grid_mode == "ragged" else _periodic_pme_model("les")
    )
    nframes, n_node, n_pair = 5, 7, 11
    topologies = build_synthetic_topologies(
        model, n_node, n_pair, dtype=torch.float64, device=env.DEVICE, nframes=nframes
    )
    lengths = {("", "frame"): nframes, ("", "node"): n_node}
    for name, topology in topologies.items():
        for field, axes in type(topology).AXES.items():
            for axis, label in axes.items():
                key = ("", label) if label in ("frame", "node") else (name, label)
                size = getattr(topology, field).shape[axis]
                assert lengths.setdefault(key, size) == size, (name, field, label)
    sizes = list(lengths.values())
    assert len(set(sizes)) == len(sizes), lengths
    assert not {2, 3} & set(sizes), lengths


@pytest.mark.parametrize("kernel", ["les", "sog"])
@REQUIRES_SUPPORTED_COMPILE
def test_periodic_compiled_matches_eager(kernel: str) -> None:
    """The compiled graph lower evaluates the periodic model like the eager one."""
    model = _periodic_model(kernel)
    coord, atype, box = _periodic_case()
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    model.train()
    runner = _CompiledModel(model, _get_model_structure_key(model))
    runner.train()
    reference = model.eval()(coord_t, atype_t, box=box_t)
    model.train()
    out = runner(coord_t, atype_t, box=box_t)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(out[key], reference[key], rtol=1e-6, atol=1e-8)
    # the backward reaches the charge network and the kernel through the
    # compiled graph
    loss = out["energy"].square().sum() + out["force"].square().sum()
    loss.backward()
    grads = [parameter.grad for parameter in model.atomic_model.long_range.parameters()]
    assert grads and all(grad is not None for grad in grads)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_model_serves_non_periodic_batches(kernel: str) -> None:
    """A periodic-enabled model keeps its non-periodic evaluation."""
    model = _periodic_model(kernel)
    plain = _model(kernel)
    plain.load_state_dict(model.state_dict())
    coord, atype = _batch()
    periodic_enabled = model(coord, atype)
    plain_out = plain(coord, atype)
    torch.testing.assert_close(periodic_enabled["energy"], plain_out["energy"])
    torch.testing.assert_close(periodic_enabled["force"], plain_out["force"])


@pytest.mark.parametrize(
    ("kernel", "mode"),
    [("les", "ragged"), ("sog", "ragged"), ("les", "fixed"), ("sog", "pme")],
)
def test_periodic_frames_are_independent(kernel: str, mode: str) -> None:
    """Empty frames contribute neither physical outputs nor parameter gradients."""
    coord, atype, box = _periodic_case()
    coord2 = np.concatenate([coord, coord + 0.1], axis=0)
    atype2 = np.concatenate([atype, atype], axis=0)
    box2 = np.concatenate([box, box * 1.1], axis=0)
    if mode == "fixed":
        model = _periodic_fixed_model(kernel, box2)
    elif mode == "pme":
        model = _periodic_pme_model(kernel, pme_spacing=2.0)
    else:
        model = _periodic_model(kernel)
    batched = model(_tensor(coord2), _tensor(atype2, torch.int64), box=_tensor(box2))
    for frame in range(2):
        alone = model(
            _tensor(coord2[frame : frame + 1]),
            _tensor(atype2[frame : frame + 1], torch.int64),
            box=_tensor(box2[frame : frame + 1]),
        )
        torch.testing.assert_close(
            alone["energy"][0], batched["energy"][frame], rtol=1e-10, atol=1e-10
        )

    model.train()
    types = _tensor(atype2, torch.int64)
    empty = torch.full_like(types, -1)
    mixed = torch.cat((types[:1], empty[1:]))
    for cell in (None, _tensor(box2)):
        for batch in (mixed, empty):
            model.zero_grad(set_to_none=True)
            out = model(_tensor(coord2), batch, box=cell)
            fields = [out[k] for k in ("energy", "atom_energy", "force", "virial")]
            for value in fields:
                assert not value[1].count_nonzero()
            sum(value.sum() for value in fields).backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(g.isfinite().all() for g in grads)
            if batch is empty:
                assert all(not t.count_nonzero() for t in (*fields, *grads))


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_serialization_round_trip(kernel: str) -> None:
    """The record keeps the periodic flag and evaluates identically."""
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP

    model = _periodic_model(kernel)
    assert model.atomic_model.required_topologies() == ("all_pairs", "k_grid")
    record = model.serialize()
    assert record["long_range"]["periodic"] is True
    reference = BaseModelDP.deserialize(record)
    assert reference.atomic_model.required_topologies() == ("all_pairs", "k_grid")
    coord, atype, box = _periodic_case()
    expected = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    ret = reference.call_common(
        coord,
        atype,
        box,
        neighbor_graph_method="dense",
    )
    np.testing.assert_allclose(
        ret["energy_redu"].reshape(-1),
        expected["energy"].detach().cpu().numpy().reshape(-1),
        rtol=1e-9,
        atol=1e-9,
    )


def _periodic_frames() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two frames of the periodic case, the second strained and shifted."""
    coord, atype, box = _periodic_case()
    strain = np.array([[1.04, 0.02, 0.0], [0.0, 0.97, 0.01], [0.03, 0.0, 1.02]])
    coord2 = np.concatenate([coord, coord @ strain.T + 0.3], axis=0)
    box2 = np.concatenate([box, box @ strain.T], axis=0)
    return coord2, np.concatenate([atype, atype], axis=0), box2


@pytest.mark.parametrize("descriptor", ["dpa4c", "dpa4"])
@pytest.mark.parametrize(
    ("kernel", "grid_mode", "suffix"),
    [("les", "ragged", ".pt2"), ("sog", "pme", ".pte"), ("sog", "fixed", ".pt2")],
)
def test_periodic_frozen_model_matches_mesh_evaluation(
    tmp_path, descriptor: str, kernel: str, grid_mode: str, suffix: str
) -> None:
    """A frozen periodic model evaluates every periodic frame on the mesh of its cell.

    Whatever its training mode, the frozen model reads the mesh of the cells
    of a batch as inputs of dynamic size, and matches the model evaluated on
    the mesh; a batch without a cell keeps the direct sum.
    """
    if suffix == ".pt2" and not mesh_freeze_supported():
        pytest.skip(f"torch {torch.__version__} cannot package the mesh evaluation")
    config = _config(kernel, descriptor=descriptor)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = grid_mode
    if grid_mode == "fixed":
        # Bounds that hold every wave number of the cells within the cutoff.
        config["long_range"]["k_grid_bounds"] = [14, 14, 14]
    model = get_model(config).to(env.DEVICE).eval()
    if descriptor == "dpa4":
        # A geometry-sensitive descriptor makes the archive evaluate its
        # descriptor computation instead of a constant read-out.
        model = _message_sensitive(model)
    frozen = tmp_path / f"periodic_{kernel}_{grid_mode}{suffix}"
    deserialize_to_file(
        str(frozen),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind="graph",
    )
    dp = DeepPot(str(frozen), auto_batch_size=False)
    assert dp.deep_eval.metadata["topologies"] == ["all_pairs", "pme_mesh"]
    mesh_model = copy.deepcopy(model)
    mesh_model.atomic_model.long_range.use_mesh_evaluation()
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    coord, atype, box = _periodic_frames()
    for frame in (slice(0, 1), slice(0, 2)):
        expected = mesh_model(
            _tensor(coord[frame]),
            _tensor(atype[frame], torch.int64),
            box=_tensor(box[frame]),
            do_atomic_virial=True,
        )
        actual = dp.eval(
            coord[frame], box[frame], atype[frame], atomic=True, mixed_type=True
        )
        for name, value in zip(names, actual, strict=True):
            np.testing.assert_allclose(
                value,
                expected[name].detach().cpu().numpy().reshape(value.shape),
                rtol=1e-10,
                atol=1e-10,
                err_msg=name,
            )
    # The mesh approximates the sum of the training mode.
    trained = model(
        _tensor(coord[:1]), _tensor(atype[:1], torch.int64), box=_tensor(box[:1])
    )
    np.testing.assert_allclose(
        dp.eval(coord[:1], box[:1], atype[:1], mixed_type=True)[0],
        trained["energy"].detach().cpu().numpy(),
        rtol=1e-5,
    )
    cluster, cluster_type = _batch()
    expected = model(cluster, cluster_type)
    actual = dp.eval(
        cluster.cpu().numpy(), None, cluster_type.cpu().numpy(), mixed_type=True
    )
    np.testing.assert_allclose(
        actual[0], expected["energy"].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(("kernel", "source"), [("les", "neutral"), ("sog", None)])
def test_periodic_compressed_frozen_model_matches_uncompressed(
    tmp_path, kernel: str, source: str | None
) -> None:
    """A compressed periodic model keeps the mesh evaluation through the freeze.

    On a CUDA device the compact canonical lower evaluates every periodic
    frame on the mesh of its cell with the long-range operator; on the CPU
    the graph lower reads the mesh. Both match the uncompressed model on the
    mesh, for a periodic frame and for a cluster.
    """
    if env.DEVICE.type != "cuda" and not mesh_freeze_supported():
        pytest.skip(f"torch {torch.__version__} cannot package the mesh evaluation")
    config = _config(kernel, constraint=None if source is None else {"source": source})
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[32, 32], activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"]["charge_net"] = {"neuron": [16, 16], "seed": 23}
    config["long_range"]["periodic"] = True
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    reference = copy.deepcopy(model)
    reference.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    frozen = tmp_path / f"periodic_compressed_{kernel}.pt2"
    deserialize_to_file(
        str(frozen),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind="auto",
    )
    dp = DeepPot(str(frozen), auto_batch_size=False)
    expected_lower = "dpa_canonical" if env.DEVICE.type == "cuda" else "graph"
    assert dp.deep_eval.metadata["lower_input_kind"] == expected_lower
    if expected_lower == "dpa_canonical":
        assert dp.deep_eval.metadata["canonical_requires_source_csr"] == (
            CHANNELS[kernel] > 1
        )
    names = ("energy", "force", "virial", "atom_energy", "atom_virial")
    rng = np.random.default_rng(3)
    box = np.array([[[12.0, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]])
    periodic = rng.uniform(0.0, 1.0, (1, 40, 3)) @ box[0]
    cluster = rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0
    atype = rng.integers(0, 2, (1, 40))
    for coord, cell in ((periodic, box), (cluster, None)):
        expected = reference(
            _tensor(coord),
            _tensor(atype, torch.int64),
            box=None if cell is None else _tensor(cell),
            do_atomic_virial=True,
        )
        actual = dp.eval(coord, cell, atype, atomic=True)
        for name, value in zip(names, actual, strict=True):
            target = expected[name].detach().cpu().numpy().reshape(value.shape)
            scale = np.abs(target).max()
            # The tables of the compressed descriptor approximate its
            # networks, to a few 1e-6 of the scale of every output.
            assert np.abs(value - target).max() <= 2e-5 * scale + 1e-5, (
                name,
                cell is None,
                np.abs(value - target).max(),
                scale,
            )
    # A cell without volume marks no system, on either lower: the graph lower
    # meets it in the neighbor search, the compact lower at its input.
    with pytest.raises((ValueError, RuntimeError), match=r"no volume|singular"):
        dp.eval(periodic, np.zeros((1, 9)), atype)


def _canonical_inputs(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
) -> tuple:
    """The compact canonical graph of the frames, as one rank builds it, and the node inputs of the module."""
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
        build_neighbor_graph,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        canonical_graph_from_neighbor_graph,
    )

    nf = atype.shape[0]
    cells = None if box is None else box.reshape(nf, 9)
    graph = build_neighbor_graph(
        coord, atype, cells, model.get_rcut(), canonicalize=True
    )
    n_node = torch.as_tensor(graph.n_node, dtype=torch.int64, device=env.DEVICE)
    graph = NeighborGraph(
        n_node=n_node,
        n_local=n_node,
        edge_index=torch.as_tensor(graph.edge_index, device=env.DEVICE),
        edge_vec=torch.as_tensor(
            graph.edge_vec, dtype=torch.float32, device=env.DEVICE
        ),
        edge_mask=torch.as_tensor(graph.edge_mask, device=env.DEVICE),
        destination_order=torch.as_tensor(graph.destination_order, device=env.DEVICE),
        destination_row_ptr=torch.as_tensor(
            graph.destination_row_ptr, dtype=torch.int64, device=env.DEVICE
        ),
        source_order=torch.as_tensor(graph.source_order, device=env.DEVICE),
        source_row_ptr=torch.as_tensor(
            graph.source_row_ptr, dtype=torch.int64, device=env.DEVICE
        ),
        destination_sorted=bool(graph.destination_sorted),
    )
    compact = canonical_graph_from_neighbor_graph(graph)
    return (
        _tensor(atype.reshape(-1), torch.int64),
        compact,
        _tensor(coord.reshape(-1, 3)),
        None if cells is None else torch.as_tensor(cells, dtype=torch.float64),
    )


# The layouts of the fused parity test: the width of the energy fitting and the
# hidden layers of the charge network, which select the per-layer kernels at
# widths of 32 and 16 and the fused network at widths of 96 and 64, and the
# frames of the batch.
FUSED_LAYOUTS = {
    "per_layer": {"width": 32, "charge": [16, 16, 16], "frames": 2},
    "fused": {"width": 96, "charge": [64, 64], "frames": 1},
}


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical lower is CUDA only"
)
@pytest.mark.parametrize("tile", [0, 16])
@pytest.mark.parametrize("layout", ["per_layer", "fused"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize(("kernel", "source"), [("les", "neutral"), ("sog", None)])
def test_fused_operator_matches_composition(
    monkeypatch,
    kernel: str,
    source: str | None,
    periodic: bool,
    layout: str,
    tile: int,
) -> None:
    """The fused long-range operator evaluates a compressed model like the composition.

    With a charge network of one channel, the compact canonical lower
    evaluates the descriptor, both networks, the long range and the force
    assembly in one operator; the composition of operators, which serves the
    other charge networks, is the reference. The energy fitting and the
    charge network take the per-layer kernels or the fused network, over the
    whole node axis or in runs of 16 nodes with a shorter last one, with and
    without the per-atom virial, on two frames, the second with fewer real
    atoms, or on one.
    """
    from deepmd.pt_expt.kernels.dpa4c import (
        canonical_long_range,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )

    shape = FUSED_LAYOUTS[layout]
    monkeypatch.setenv("DP_NODE_TILE", str(tile))
    config = _config(kernel, constraint=None if source is None else {"source": source})
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[shape["width"]] * 2, activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"].update(
        channels=1,
        charge_net={"neuron": shape["charge"], "seed": 23},
        periodic=periodic,
    )
    if kernel == "sog":
        config["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 4}
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    if periodic:
        model.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    assert canonical_long_range.fused_long_range_eligible(model.atomic_model.long_range)
    frames = shape["frames"]
    rng = np.random.default_rng(3)
    box = np.array([[[12.0, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]] * frames)
    coord = (
        rng.uniform(0.0, 1.0, (frames, 30, 3)) @ box[0]
        if periodic
        else (rng.uniform(0.0, 7.0, (frames, 30, 3)) + 100.0)
    )
    atype = rng.integers(0, 2, (frames, 30))
    atype[-1, 24:] = -1
    atype_t, graph, coord_t, box_t = _canonical_inputs(
        model, coord, atype, box if periodic else None
    )
    # The rules of the fitting routes take the network of the layout on every
    # run of the energy fitting and of the charge network; a device on which
    # they send the runs of the fused layout to the per-layer kernels has no
    # fused network to compare.
    nodes = atype_t.shape[0]
    runs = {nodes} if tile == 0 else {tile, nodes % tile or tile}
    networks = (
        model.atomic_model.fitting_net,
        model.atomic_model.long_range.charge_net,
    )
    weights = [fitting_operator_arguments(network).weights for network in networks]
    routes = [
        int(torch.ops.deepmd.graph_fitting_route_rule(ws, n))
        for ws in weights
        for n in runs
    ]
    if layout == "fused" and -1 in routes:
        pytest.skip("the fitting rules take the per-layer kernels on this device")
    assert all((route == -1) == (layout == "per_layer") for route in routes), routes

    def evaluate(do_atomic_virial: bool) -> dict[str, torch.Tensor]:
        return model.forward_lower_canonical_graph(
            atype_t,
            graph.n_node,
            graph.n_local,
            graph.source,
            graph.edge_vec,
            graph.destination_row_ptr,
            graph.source_row_ptr,
            graph.source_order,
            do_atomic_virial=do_atomic_virial,
            coord=coord_t,
            box=box_t,
        )

    for do_atomic_virial in (True, False):
        fused = evaluate(do_atomic_virial)
        with monkeypatch.context() as patch:
            patch.setattr(
                canonical_long_range, "fused_long_range_eligible", lambda _: False
            )
            composed = evaluate(do_atomic_virial)
        assert set(fused) == set(composed)
        for key, value in composed.items():
            # Both evaluate in float32 and sum in other orders, so they agree
            # to a few roundings of the largest entry of each output; the
            # long range dominates these outputs.
            expected = value.detach().to(torch.float64)
            error = (fused[key].detach().to(torch.float64) - expected).abs().max()
            scale = expected.abs().max()
            assert error <= 1e-5 * scale + 1e-6, (key, error.item(), scale.item())


#: Bit widths of the template parameters of a fused fitting shape in its route
#: key (FusedShape::key of graph_fitting.cu), from the lowest bit up.
_SHAPE_KEY_FIELDS = (9, 6, 6, 6, 6, 6, 6, 6, 7, 4)


def _fused_shape_name(key: int) -> str:
    """Return the template arguments of the fused shape of a route key, as a trace names them."""
    values = []
    for bits in _SHAPE_KEY_FIELDS:
        values.append(key & ((1 << bits) - 1))
        key >>= bits
    return "FusedShape<" + ", ".join(str(v) for v in values) + ">"


def _network_routes(regime: str) -> dict:
    """Evaluate the fused long-range operator under every route of either network.

    Builds a compressed model with an energy fitting of width 96 and a charge
    network of width 64 on a cluster of a run of fewer 32-node panels than
    multiprocessors (``latency``) or of more (``throughput``), and evaluates
    the operator under empty tables, the rules, under a table naming each
    route of one network at a time, under the table that the route tuner holds
    for the charge network, as the energy model looks it up, here a route
    besides its rule, and, split into a full run and a shorter tail, under
    tables that send one of them to the per-layer kernels of the charge
    network and the other to a fused shape, and both to fused shapes. The
    fitting kernels of an evaluation come from a kernel trace.

    Returns
    -------
    dict
        ``rules``, the fitting kernels of the rules; ``routes``, for every
        untiled table, whether all six outputs equal those of the rules bit
        for bit and its fitting kernels; ``mixed``, the same for every mixed
        table against the rules tiled alike, with its launches of the
        per-layer forward kernels; and ``fused_layers``, those launches with
        both runs of the charge network on fused shapes, or ``None`` where
        either run has no fused shape.
    """
    from torch.profiler import (
        ProfilerActivity,
        profile,
    )

    from deepmd.pt_expt.kernels import (
        fitting_routes,
    )
    from deepmd.pt_expt.kernels.dpa4c.canonical_long_range import (
        dpa4c_canonical_compress_long_range_energy_force,
    )
    from deepmd.pt_expt.kernels.fitting_routes import (
        PER_LAYER,
        ROUTE_TABLE_MAGIC,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )
    from deepmd.pt_expt.model.make_model import (
        fused_atom_bias,
    )

    config = _config("les", constraint={"source": "neutral"})
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[96] * 2, activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"].update(channels=1, charge_net={"neuron": [64, 64], "seed": 23})
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for parameter in model.parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter))
    model.atomic_model.enable_compression(0.5)
    device = env.DEVICE.index or 0
    multiprocessors = torch.cuda.get_device_properties(env.DEVICE).multi_processor_count
    nodes = 30 if regime == "latency" else int(32 * multiprocessors * 1.5)
    rng = np.random.default_rng(3)
    # A cluster of about one atom per 20 cubic angstroms.
    side = (20.0 * nodes) ** (1.0 / 3.0)
    coord = rng.uniform(0.0, side, (1, nodes, 3)) + 100.0
    atype = rng.integers(0, 2, (1, nodes))
    atype_t, graph, coord_t, _ = _canonical_inputs(model, coord, atype, None)
    learned, _ = model.atomic_model.fused_decomposition()
    atom_bias = fused_atom_bias(model.atomic_model, learned)
    fingerprint = [
        int(v) for v in torch.ops.deepmd.graph_fitting_route_fingerprint(device)
    ]

    def evaluate(routes: list[int], charge_routes: list[int]) -> tuple:
        return dpa4c_canonical_compress_long_range_energy_force(
            learned.descriptor,
            learned.fitting_net,
            learned.long_range,
            graph,
            atype_t,
            coord_t,
            None,
            None,
            atom_bias,
            fitting_routes=routes,
            charge_fitting_routes=charge_routes,
        )

    def choices(width: int, size: int = nodes) -> list[int]:
        fused = torch.ops.deepmd.graph_fitting_route_choices(device, width, size)
        return [PER_LAYER, *(int(key) for key in fused)]

    def kernel_names(call: Any) -> list[str]:
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            call()
            torch.cuda.synchronize()
        names = [
            event.name
            for event in trace.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert names, "the profiler recorded no CUDA kernel"
        return names

    def kernels(call: Any) -> list[str]:
        names = kernel_names(call)
        return sorted(
            {name for name in names if "fused_network_kernel" in name}
            | {"per-layer" for name in names if "layer_forward_kernel" in name}
        )

    def layer_launches(call: Any) -> int:
        return sum("layer_forward_kernel" in name for name in kernel_names(call))

    results = {}
    with torch.no_grad():
        rules = evaluate([], [])
        tables = [
            ("energy", c, [ROUTE_TABLE_MAGIC, *fingerprint, 1, c], [])
            for c in choices(96)
        ]
        tables += [
            ("charge", c, [], [ROUTE_TABLE_MAGIC, *fingerprint, 1, c])
            for c in choices(64)
        ]
        charge_net = learned.long_range.charge_net
        rule = int(
            torch.ops.deepmd.graph_fitting_route_rule(
                fitting_operator_arguments(charge_net).weights, nodes
            )
        )
        measured = next(c for c in choices(64) if c != rule)
        key = (
            fitting_routes._fingerprint(env.DEVICE),
            fitting_routes.network_key(charge_net),
        )
        table = (ROUTE_TABLE_MAGIC, *fingerprint, 1, measured)
        fitting_routes._ROUTE_TABLES[key] = table
        tables.append(
            ("charge-measured", measured, [], fitting_routes.fitting_routes(charge_net))
        )
        for network, choice, routes, charge_routes in tables:
            routed = evaluate(routes, charge_routes)
            equal = all(
                torch.equal(expected, actual)
                for expected, actual in zip(rules, routed, strict=True)
            )
            launched = kernels(lambda: evaluate(routes, charge_routes))
            results[f"{network} {choice}"] = {"equal": equal, "kernels": launched}
        rules_kernels = kernels(lambda: evaluate([], []))
        # One full run and a shorter tail, of which one takes the per-layer
        # kernels of the charge network and the other a fused shape, against
        # both on fused shapes.
        tile = nodes // 2 + 1
        tail = nodes - tile
        os.environ["DP_NODE_TILE"] = str(tile)
        tiled_rules = evaluate([], [])
        fused_tail, fused_full = choices(64, tail)[1:2], choices(64, tile)[1:2]
        mixed = {}
        fused_layers = None

        def two_runs(tail_route: int, full_route: int) -> list[int]:
            return [ROUTE_TABLE_MAGIC, *fingerprint, 2, tail, tail_route, full_route]

        if fused_tail and fused_full:
            # The per-layer kernels of the energy fitting alone.
            table = two_runs(*fused_tail, *fused_full)
            fused_layers = layer_launches(lambda: evaluate([], table))
            pairs = [(PER_LAYER, *fused_full), (*fused_tail, PER_LAYER)]
            for tail_route, full_route in pairs:
                table = two_runs(tail_route, full_route)
                routed = evaluate([], table)
                equal = all(
                    torch.equal(expected, actual)
                    for expected, actual in zip(tiled_rules, routed, strict=True)
                )
                mixed[f"{tail_route} {full_route}"] = {
                    "equal": equal,
                    "kernels": kernels(lambda: evaluate([], table)),
                    "layers": layer_launches(lambda: evaluate([], table)),
                }
        del os.environ["DP_NODE_TILE"]
    return {
        "rules": rules_kernels,
        "routes": results,
        "mixed": mixed,
        "fused_layers": fused_layers,
    }


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical lower is CUDA only"
)
@pytest.mark.parametrize("regime", ["latency", "throughput"])  # run size regime
def test_every_network_route_returns_the_bits_of_the_rules(regime: str) -> None:
    """Every route of either network gives the outputs of the rules bit for bit.

    The fused long-range operator evaluates the energy fitting and the charge
    network of a module by a fitting-route table each. A table that names the
    per-layer kernels or a fused shape for one network routes that network
    there and leaves the other at its rules, which the fitting kernels of a
    trace show, and every route evaluates the same contractions in the same
    order, so all six outputs equal those of the rules, which empty tables
    take. The table that the route tuner holds for the charge network, as the
    energy model looks it up, routes it as well, and a tiled call whose full
    run and tail take the per-layer kernels and a fused shape of the charge
    network, in either order, keeps the bits of the rules. The trace runs in a
    process of its own, untiled but for that call, since CUPTI can stop
    delivering kernel records late in a long process. A run of fewer 32-node
    panels than multiprocessors and one of more cover the latency and the
    throughput shapes.
    """
    from deepmd.pt_expt.kernels.fitting_routes import (
        PER_LAYER,
    )

    root = pathlib.Path(__file__).parents[__name__.count(".")]
    code = (
        "import importlib, json, sys\n"
        f"sys.path[:0] = {[str(root), *sys.path]!r}\n"
        f"module = importlib.import_module({__name__!r})\n"
        f"print('result:', json.dumps(module._network_routes({regime!r})))\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "DP_NODE_TILE": "0"},
    )
    assert process.returncode == 0, process.stdout + "\n" + process.stderr
    (report,) = [
        line for line in process.stdout.splitlines() if line.startswith("result:")
    ]
    report = json.loads(report.removeprefix("result:"))
    rules, results = report["rules"], report["routes"]
    fused = [label for label in results if int(label.split()[1]) != PER_LAYER]
    assert any(label.startswith("charge") for label in fused), (
        "no fused shape of the charge network runs on this device"
    )

    def shapes(kernels: list[str], width: int) -> list[str]:
        return [k for k in kernels if f"FusedShape<{width}," in k]

    for label, result in results.items():
        network, choice = label.split()[0], int(label.split()[1])
        assert result["equal"], label
        width, other = (96, 64) if network == "energy" else (64, 96)
        own = shapes(result["kernels"], width)
        if choice == PER_LAYER:
            assert not own and "per-layer" in result["kernels"], (label, result)
        else:
            shape = _fused_shape_name(choice)
            assert own and all(shape in k for k in own), (label, result)
        assert shapes(result["kernels"], other) == shapes(rules, other), (
            label,
            result,
            rules,
        )
    assert report["mixed"], "no fused shape of the charge network serves both runs"
    for label, result in report["mixed"].items():
        assert result["equal"], label
        assert shapes(result["kernels"], 64), (label, result)
        # The run of the per-layer kernels of the charge network adds layer
        # launches to those of the energy fitting.
        assert result["layers"] > report["fused_layers"], (label, result, report)


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical lower is CUDA only"
)
@pytest.mark.parametrize("charge_width", [64, 96])  # charge network width
def test_the_route_tuner_measures_the_charge_network(
    monkeypatch, charge_width: int
) -> None:
    """The route tuner measures the charge network of a fused module apart.

    The tuner records a table for the energy fitting and one for the charge
    network, each under its own network key, which the energy model passes to
    the fused long-range operator; a charge network of the shape of the
    energy fitting shares its key and its table, measured once. The
    measurement itself is replaced by a stand-in that records which network
    it times.
    """
    from deepmd.pt_expt.kernels import (
        fitting_routes,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        FittingArguments,
        fitting_operator_arguments,
    )

    config = _config("les", constraint={"source": "neutral"})
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[96] * 2, activation_function="silu", resnet_dt=False
    )
    config["fitting_net"]["precision"] = "float32"
    config["long_range"].update(
        channels=1,
        charge_net={"neuron": [charge_width] * 2, "seed": 23},
    )
    config["long_range"]["charge_net"].update(
        activation_function="silu", resnet_dt=False
    )
    model = get_model(config).to(env.DEVICE).eval()
    model.atomic_model.enable_compression(0.5)
    learned, _ = model.atomic_model.fused_decomposition()
    energy_key = fitting_routes.network_key(learned.fitting_net)
    charge_key = fitting_routes.network_key(learned.long_range.charge_net)
    assert energy_key is not None and charge_key is not None
    assert (energy_key == charge_key) == (charge_width == 96)

    measured = []

    def measure(
        bench: object, network: FittingArguments, largest: int
    ) -> tuple[list[int], list[int]]:
        measured.append(int(network.weights[0].shape[1]))
        return [], [fitting_routes.RULES]

    tables: dict = {}
    monkeypatch.setattr(fitting_routes, "_ROUTE_TABLES", tables)
    monkeypatch.setattr(fitting_routes, "_measure", measure)
    device = torch.device("cuda", env.DEVICE.index or 0)
    fitting_routes.tune_fitting_routes(model, 0, device)
    fingerprint = fitting_routes._fingerprint(device)
    assert set(tables) == {(fingerprint, energy_key), (fingerprint, charge_key)}
    assert sorted(measured) == sorted({96, charge_width})
    for network in (learned.fitting_net, learned.long_range.charge_net):
        widths = [int(w.shape[1]) for w in fitting_operator_arguments(network).weights]
        assert widths[0] in measured


def test_library_without_the_fused_operator_keeps_the_composition(monkeypatch) -> None:
    """A library without the fused long-range operator evaluates the composition.

    The fused operator is optional beside the short-range suite: with it, the
    resolved canonical route and archive metadata mark the source CSR unneeded;
    without it, the same fuseable model takes the composition of operators and
    marks the source CSR required.
    """
    from deepmd.pt_expt.kernels.dpa4c import (
        canonical,
        canonical_long_range,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        CANONICAL_LOWER_KIND,
    )
    from deepmd.pt_expt.utils.serialization import (
        _collect_metadata,
    )

    config = _config("les")
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[32, 32],
        activation_function="silu",
        resnet_dt=False,
        precision="float32",
    )
    config["long_range"]["charge_net"] = {
        "neuron": [16, 16],
        "precision": "float32",
        "seed": 23,
    }
    model = get_model(config).to("cpu").eval()
    model.atomic_model.enable_compression(0.5)
    monkeypatch.setattr(long_range_kernels, "op_available", lambda: True)

    target = torch.device("cuda")
    for fused_available in (True, False):
        monkeypatch.setattr(
            canonical,
            "operator_available",
            lambda name, fused_available=fused_available: (
                fused_available
                or name != "dpa4c_canonical_compress_long_range_energy_force"
            ),
        )
        assert canonical.op_available()
        assert canonical.long_range_op_available() is fused_available
        assert (
            canonical_long_range.fused_long_range_eligible(
                model.atomic_model.long_range
            )
            is fused_available
        )
        route = resolve_canonical_lower(model, device=target)
        assert route.status is CanonicalStatus.SELECTED
        assert route.evaluator == "dpa4c"
        assert route.requires_source_csr is (not fused_available)
        metadata = _collect_metadata(
            model,
            spin_scheme=None,
            lower_kind=CANONICAL_LOWER_KIND,
            canonical_route=route,
        )
        assert metadata["canonical_requires_source_csr"] is (not fused_available)


# ---------------------------------------------------------------------------
# Periodic fixed k-grid mode
# ---------------------------------------------------------------------------


def _periodic_fixed_model(
    kernel: str, boxes: np.ndarray | None = None, **kwargs: object
) -> torch.nn.Module:
    """A periodic model in the fixed k-grid mode, sized by the given cells."""
    config = _config(kernel, **kwargs)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = "fixed"
    model = get_model(config).to(env.DEVICE).eval()
    if boxes is not None:
        boxes = torch.as_tensor(np.asarray(boxes, dtype=np.float64).reshape(-1, 9))
        model.atomic_model.long_range.compute_input_stats([{"box": boxes}])
    return model


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_matches_ragged(kernel: str) -> None:
    """The fixed grid with its mask evaluates like the ragged enumeration."""
    coord, atype, box = _periodic_case()
    ragged = _periodic_model(kernel)
    fixed = _periodic_fixed_model(kernel, box)
    # the state dicts of the two grid modes differ by the fixed grid buffer
    fixed.load_state_dict(ragged.state_dict(), strict=False)
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    expected = ragged(coord_t, atype_t, box=box_t)
    got = fixed(coord_t, atype_t, box=box_t)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(got[key], expected[key], rtol=1e-9, atol=1e-12)
    # the gradient reaches the charge network and the kernel without NaN,
    # though masked points carry a singular kernel transform nowhere
    fixed.train()
    out = fixed(coord_t, atype_t, box=box_t)
    loss = out["energy"].square().sum() + out["force"].square().sum()
    loss.backward()
    grads = [
        parameter.grad
        for parameter in fixed.atomic_model.long_range.parameters()
        if parameter.grad is not None
    ]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_mixed_cells(kernel: str) -> None:
    """One shared grid serves a batch of different cells, each masked to its sphere."""
    coord, atype, box = _periodic_case()
    coord2 = np.concatenate([coord, coord + 0.1], axis=0)
    atype2 = np.concatenate([atype, atype], axis=0)
    box2 = np.concatenate([box, box * 1.4], axis=0)
    fixed = _periodic_fixed_model(kernel, box2)
    ragged = _periodic_model(kernel)
    ragged.load_state_dict(fixed.state_dict(), strict=False)
    coord_t, atype_t, box_t = (
        _tensor(coord2),
        _tensor(atype2, torch.int64),
        _tensor(box2),
    )
    batched = fixed(coord_t, atype_t, box=box_t)
    expected = ragged(coord_t, atype_t, box=box_t)
    torch.testing.assert_close(
        batched["energy"], expected["energy"], rtol=1e-9, atol=1e-12
    )
    torch.testing.assert_close(
        batched["force"], expected["force"], rtol=1e-9, atol=1e-12
    )
    # the batched energy of a frame equals its standalone evaluation
    for frame in range(2):
        alone = fixed(
            _tensor(coord2[frame : frame + 1]),
            _tensor(atype2[frame : frame + 1], torch.int64),
            box=_tensor(box2[frame : frame + 1]),
        )
        torch.testing.assert_close(
            alone["energy"][0], batched["energy"][frame], rtol=1e-10, atol=1e-10
        )


def _kspace_reference_bounded(
    coord: np.ndarray,
    charge: np.ndarray,
    box: np.ndarray,
    kernel: str,
    bounds: np.ndarray,
) -> float:
    """The k-space reference of :func:`_kspace_reference` restricted to the
    integer indices within ``bounds`` — the truncated sum of a fixed grid.
    """
    rec = 2.0 * np.pi * np.linalg.inv(box)
    if kernel == "les":
        k_max = 2.0 * 0.8 * np.sqrt(np.log(1e8))
    else:
        k_max = np.sqrt(2.0 * np.log(1e8)) / 0.8
    grids = np.meshgrid(
        *[np.arange(-n, n + 1, dtype=float) for n in bounds], indexing="ij"
    )
    n_all = np.stack(grids, axis=-1).reshape(-1, 3)
    k = n_all @ rec.T
    k2 = np.sum(k * k, axis=-1)
    keep = (k2 > 0) & (k2 <= k_max * k_max)
    k, k2 = k[keep], k2[keep]
    phase = k @ coord.T
    rho = (np.cos(phase) + 1j * np.sin(phase)) @ charge
    s_sq = (np.abs(rho) ** 2).sum(axis=-1)
    if kernel == "les":
        k_hat = 4.0 * np.pi * np.exp(-k2 / (4.0 * 0.8**2)) / k2
        k0 = 2.0 * 0.8 / np.sqrt(np.pi)
    else:
        amplitude = np.array([0.7, -0.2, 0.1])
        width = np.array([0.8, 1.7, 3.2])
        k_hat = np.sum(
            amplitude[None, :]
            * (2.0 * np.pi) ** 1.5
            * width[None, :] ** 3
            * np.exp(-0.5 * k2[:, None] * width[None, :] ** 2),
            axis=-1,
        )
        k0 = amplitude.sum()
    volume = abs(np.linalg.det(box))
    return float(
        COULOMB_CONSTANT
        * ((k_hat * s_sq).sum() / (2 * volume) - 0.5 * k0 * (charge * charge).sum())
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_truncates_oversized_cells(kernel: str) -> None:
    """A cell beyond the grid is evaluated with the grid alone, not an error."""
    coord, atype, box = _periodic_case()
    model = _periodic_fixed_model(kernel, box, constraint=None)
    _set_constant_charges(model, [1.0, -0.5])
    big_box = box * 3.0
    with pytest.warns(UserWarning, match="truncated"):
        out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(big_box))
    bounds = model.atomic_model.long_range.k_grid_bounds.detach().cpu().numpy()
    charge = np.zeros((6, CHANNELS[kernel]))
    charge[:, 0] = [1.0, -0.5, 1.0, -0.5, -0.5, 1.0]
    expected = _kspace_reference_bounded(coord[0], charge, big_box[0], kernel, bounds)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_needs_statistics_or_bounds(kernel: str) -> None:
    """Without statistics or explicit bounds the grid is not sized; bounds skip them."""
    coord, atype, box = _periodic_case()
    unsized = _periodic_fixed_model(kernel)
    with pytest.raises(ValueError, match="not sized yet"):
        unsized(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    config = _config(kernel)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = "fixed"
    config["long_range"]["k_grid_bounds"] = [12, 12, 12]
    model = get_model(config).to(env.DEVICE).eval()
    np.testing.assert_array_equal(
        model.atomic_model.long_range.k_grid_bounds.cpu().numpy(), [12, 12, 12]
    )
    out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    reference = _periodic_model(kernel)
    reference.load_state_dict(model.state_dict(), strict=False)
    expected = reference(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    torch.testing.assert_close(out["energy"], expected["energy"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_restores_from_state_dict(kernel: str) -> None:
    """The state dict of a sized grid loads into an unsized model, as a checkpoint does."""
    coord, atype, box = _periodic_case()
    model = _periodic_fixed_model(kernel, box)
    restored = _periodic_fixed_model(kernel)
    restored.load_state_dict(model.state_dict())
    args = (_tensor(coord), _tensor(atype, torch.int64))
    expected = model(*args, box=_tensor(box))
    got = restored(*args, box=_tensor(box))
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(got[key], expected[key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_serialization_round_trip(kernel: str) -> None:
    """The record keeps the sized grid and evaluates identically."""
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP

    coord, atype, box = _periodic_case()
    model = _periodic_fixed_model(kernel, box)
    record = model.serialize()
    assert record["long_range"]["k_grid_mode"] == "fixed"
    assert "k_grid_bounds" in record["long_range"]
    reference = BaseModelDP.deserialize(record)
    assert reference.atomic_model.long_range.k_grid_mode == "fixed"
    expected = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    ret = reference.call_common(coord, atype, box, neighbor_graph_method="dense")
    np.testing.assert_allclose(
        ret["energy_redu"].reshape(-1),
        expected["energy"].detach().cpu().numpy().reshape(-1),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
@REQUIRES_SUPPORTED_COMPILE
def test_periodic_fixed_grid_compiled_matches_eager(kernel: str) -> None:
    """The compiled graph lower evaluates the fixed-grid model like the eager one."""
    coord, atype, box = _periodic_case()
    model = _periodic_fixed_model(kernel, box)
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    model.train()
    runner = _CompiledModel(model, _get_model_structure_key(model))
    runner.train()
    reference = model.eval()(coord_t, atype_t, box=box_t)
    model.train()
    out = runner(coord_t, atype_t, box=box_t)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(out[key], reference[key], rtol=1e-6, atol=1e-8)
    loss = out["energy"].square().sum() + out["force"].square().sum()
    loss.backward()
    grads = [parameter.grad for parameter in model.atomic_model.long_range.parameters()]
    assert grads and all(grad is not None for grad in grads)


# ---------------------------------------------------------------------------
# Periodic decoupled k grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_decoupled_grid_ignores_kernel_drift(kernel: str) -> None:
    """A decoupled model selects the k points with the initial kernel but
    evaluates them with the live one: the drift moves the energy, not the grid.
    """
    config = _config(kernel)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = "ragged"
    config["long_range"]["decouple_k_grid"] = True
    model = get_model(config).to(env.DEVICE).eval()
    coord, atype, box = _periodic_case()
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    long_range = model.atomic_model.long_range
    grid_args = (
        coord_t.reshape(-1, 3),
        torch.tensor([6], dtype=torch.int64, device=env.DEVICE),
        box_t,
    )
    build = model.atomic_model.build_topologies
    before = build(*grid_args, atype=atype_t.reshape(-1))["k_grid"]
    energy_before = model(coord_t, atype_t, box=box_t)["energy"]
    # move the kernel far enough that a coupled grid would change
    with torch.no_grad():
        if kernel == "les":
            long_range.kernel.log_alpha.add_(1.0)
        else:
            long_range.kernel.log_width.sub_(1.0)
    after = build(*grid_args, atype=atype_t.reshape(-1))["k_grid"]
    torch.testing.assert_close(after.vec, before.vec)
    torch.testing.assert_close(after.mask, before.mask)
    # the kernel values still follow the live parameters
    energy_after = model(coord_t, atype_t, box=box_t)["energy"]
    assert not torch.allclose(energy_after, energy_before)
    # and the drifted kernel still takes a finite gradient through the graph
    model.train()
    out = model(coord_t, atype_t, box=box_t)
    loss = out["energy"].square().sum() + out["force"].square().sum()
    loss.backward()
    kernel_grads = [parameter.grad for parameter in long_range.kernel.parameters()]
    assert kernel_grads and all(
        grad is not None and torch.isfinite(grad).all() for grad in kernel_grads
    )


# ---------------------------------------------------------------------------
# Periodic PME mesh mode
# ---------------------------------------------------------------------------


def _periodic_pme_model(kernel: str, **kwargs: object) -> torch.nn.Module:
    """A periodic model in the PME mesh mode, ``pme_spacing`` and ``pme_order`` in ``kwargs``."""
    pme_kwargs = {
        key: kwargs.pop(key) for key in ("pme_spacing", "pme_order") if key in kwargs
    }
    config = _config(kernel, **kwargs)
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = "pme"
    config["long_range"].update(pme_kwargs)
    return get_model(config).to(env.DEVICE).eval()


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_pme_matches_kspace_reference(kernel: str) -> None:
    """With fixed charges the PME energy approaches the converged k-space sum."""
    model = _periodic_pme_model(kernel, constraint=None)
    _set_constant_charges(model, [1.0, -0.5])
    coord, atype, box = _periodic_case()
    out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    charge = np.zeros((6, CHANNELS[kernel]))
    charge[:, 0] = [1.0, -0.5, 1.0, -0.5, -0.5, 1.0]
    expected = _kspace_reference(coord[0], charge, box[0], kernel)
    # The default mesh approximates the reciprocal sum within a few parts in a
    # million; the energy, less the self term, is several times smaller.
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-5)
    np.testing.assert_allclose(out["atom_energy"].sum().item(), expected, rtol=1e-5)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_pme_force_virial_match_finite_differences(kernel: str) -> None:
    """Force and strain virial are the exact derivatives of the PME energy."""
    model = _periodic_pme_model(kernel)
    coord, atype, box = _periodic_case()
    coord_t, atype_t, box_t = (
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )
    out = model(coord_t, atype_t, box=box_t)

    def energy(c: np.ndarray, b: np.ndarray) -> float:
        return model(_tensor(c), atype_t, box=_tensor(b))["energy"].item()

    h = 1e-5
    force_fd = np.zeros((6, 3))
    for i in range(6):
        for d in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[0, i, d] += h
            minus[0, i, d] -= h
            force_fd[i, d] = -(energy(plus, box) - energy(minus, box)) / (2 * h)
    np.testing.assert_allclose(
        out["force"][0].detach().cpu().numpy(), force_fd, atol=1e-5
    )

    # the strain family of the mesh strain leaf: r -> (I + eps) r and
    # B -> B (I + eps)^T leave the fractional coordinates invariant
    virial_fd = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            strain = np.zeros((3, 3))
            strain[a, b] = h
            plus = coord @ (np.eye(3) + strain).T
            minus = coord @ (np.eye(3) - strain).T
            box_plus = box @ (np.eye(3) + strain).T
            box_minus = box @ (np.eye(3) - strain).T
            virial_fd[a, b] = -(energy(plus, box_plus) - energy(minus, box_minus)) / (
                2 * h
            )
    np.testing.assert_allclose(
        out["virial"][0].detach().cpu().numpy().reshape(3, 3), virial_fd, atol=1e-4
    )


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_pme_frames_are_independent(kernel: str) -> None:
    """Frames on one mesh are independent; a larger cell sharing the batch refines it.

    The frames of a batch share the mesh that resolves the largest cell, so a
    smaller cell evaluated beside a larger one sees a finer mesh, which moves
    its energy by less than the accuracy of the mesh.
    """
    model = _periodic_pme_model(kernel)
    coord, atype, box = _periodic_case()
    atype2 = np.concatenate([atype, atype], axis=0)
    coord2 = np.concatenate([coord, coord + 0.1], axis=0)
    for box2, rtol in (
        (np.concatenate([box, box], axis=0), 1e-10),
        (np.concatenate([box, box * 1.3], axis=0), 1e-6),
    ):
        batched = model(
            _tensor(coord2), _tensor(atype2, torch.int64), box=_tensor(box2)
        )
        for frame in range(2):
            alone = model(
                _tensor(coord2[frame : frame + 1]),
                _tensor(atype2[frame : frame + 1], torch.int64),
                box=_tensor(box2[frame : frame + 1]),
            )
            torch.testing.assert_close(
                alone["energy"][0], batched["energy"][frame], rtol=rtol, atol=1e-10
            )


@pytest.mark.parametrize(
    ("kernel", "module"),
    [("les", "latent_charge"), ("sog", "latent_charge")],
)
def test_periodic_pme_serves_non_periodic_batches(
    kernel: str, module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A minimal mesh skips interpolation but retains real cells' self terms."""
    from deepmd.dpmodel.long_range import (
        reciprocal,
    )

    def unexpected_stencil(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A mesh without spectral modes needs no stencil")

    model = _periodic_pme_model(kernel, module=module)
    plain = _model(kernel, module=module)
    plain.load_state_dict(model.state_dict())
    coord, atype = _batch()
    monkeypatch.setattr(reciprocal, "_stencil", unexpected_stencil)
    mesh_out = model(coord, atype)
    plain_out = plain(coord, atype)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(mesh_out[key], plain_out[key])

    if kernel == "les":
        # A wide Gaussian leaves only the self correction in this cell.
        with torch.no_grad():
            model.atomic_model.long_range.kernel.log_alpha.fill_(np.log(0.03))
        explicit = _periodic_model(kernel, module=module)
        explicit.load_state_dict(model.state_dict())
        coord, atype, box = _periodic_case()
        inputs = (_tensor(coord), _tensor(atype, torch.int64))
        expected = explicit(*inputs, box=_tensor(box))
        periodic = model(*inputs, box=_tensor(box))
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(periodic[key], expected[key])
        # Self-energy retains full gradients w.r.t. sources, kernel,
        # and descriptor on a real 2x2x2 periodic mesh.
        lr = model.atomic_model.long_range
        checked_params = [
            ("charge_net", next(lr.charge_net.parameters())),
            ("kernel", next(lr.kernel.parameters())),
            ("descriptor", next(model.atomic_model.descriptor.parameters())),
        ]
        pme_grads = torch.autograd.grad(
            periodic["energy"].sum(), [p for _, p in checked_params]
        )
        exp_lr = explicit.atomic_model.long_range
        exp_params = [
            next(exp_lr.charge_net.parameters()),
            next(exp_lr.kernel.parameters()),
            next(explicit.atomic_model.descriptor.parameters()),
        ]
        exp_grads = torch.autograd.grad(expected["energy"].sum(), exp_params)
        for (name, _), g_pme, g_exp in zip(
            checked_params, pme_grads, exp_grads, strict=True
        ):
            torch.testing.assert_close(g_pme, g_exp, msg=f"2x2x2 grad {name}")
            if name in ("charge_net", "kernel"):
                assert torch.count_nonzero(g_pme) > 0, f"zero 2x2x2 grad for {name}"

    # Missing declared reciprocal topology must raise instead of silently
    # dropping the periodic contribution.
    coord_m, atype_m, box_m = _periodic_case()
    flat_c = _tensor(coord_m).reshape(-1, 3)
    flat_a = _tensor(atype_m, torch.int64).reshape(-1)
    n_node = torch.tensor([flat_a.shape[0]], dtype=torch.int64, device=env.DEVICE)
    full_topos = model.atomic_model.build_topologies(
        flat_c, n_node, _tensor(box_m), atype=flat_a
    )
    assert set(full_topos) == {ALL_PAIRS, PME_MESH}
    lr = model.atomic_model.long_range
    dummy_d = torch.zeros(
        (flat_a.shape[0], lr.charge_net.dim_descrpt),
        dtype=torch.float64,
        device=env.DEVICE,
    )
    with pytest.raises(KeyError, match=PME_MESH):
        lr.call_graph(
            dummy_d,
            flat_a,
            flat_a >= 0,
            n_node,
            {ALL_PAIRS: full_topos[ALL_PAIRS]},
        )


@pytest.mark.parametrize(
    ("kernel", "module"),
    [("les", "latent_charge"), ("sog", "latent_charge")],
)
def test_periodic_pme_serialization_round_trip(kernel: str, module: str) -> None:
    """The record keeps the pme mode and the order, and evaluates identically."""
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP

    coord, atype, box = _periodic_case()
    model = _periodic_pme_model(kernel, pme_order=6, module=module)
    record = model.serialize()
    assert record["long_range"]["k_grid_mode"] == "pme"
    assert record["long_range"]["pme_order"] == 6
    reference = BaseModelDP.deserialize(record)
    assert reference.atomic_model.long_range.k_grid_mode == "pme"
    expected = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    ret = reference.call_common(coord, atype, box, neighbor_graph_method="dense")
    np.testing.assert_allclose(
        ret["energy_redu"].reshape(-1),
        expected["energy"].detach().cpu().numpy().reshape(-1),
        rtol=1e-9,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    ("kernel", "module"),
    [("les", "latent_charge"), ("sog", "latent_charge")],
)
@REQUIRES_SUPPORTED_COMPILE
def test_periodic_pme_compiled_matches_eager(kernel: str, module: str) -> None:
    """PME training preserves the energy derivatives and force-loss gradients."""
    if not mesh_compile_supported(env.DEVICE):
        pytest.skip(f"torch {torch.__version__} miscompiles the mesh virial here")
    model = _periodic_pme_model(kernel, module=module, pme_spacing=4.5).train()
    coord, atype, _ = _periodic_case()
    coord_t = _tensor(coord)
    atype_t = _tensor(atype, torch.int64)
    box_normal = _tensor(np.diag([24.0, 24.0, 24.0])[None])
    box_2x2x2 = _tensor(np.diag([7.2, 7.2, 7.2])[None])
    box_4x4x2 = _tensor(np.diag([15.0, 15.0, 7.2])[None])
    runner = _CompiledModel(model, _get_model_structure_key(model)).train()

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        loss = (
            result["energy"].square().sum()
            + result["force"].square().sum()
            + result["virial"].square().sum()
        )
        parameters = tuple(model.atomic_model.long_range.parameters())
        return torch.autograd.grad(loss, parameters)

    # The same model alternates boxless, normal periodic, real 2^3, and 4x4x2.
    cells = (None, box_normal, box_2x2x2, box_4x4x2, None)
    for cell in cells:
        reference = model(coord_t, atype_t, box=cell)
        out = runner(coord_t, atype_t, box=cell)
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(out[key], reference[key], rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(
            gradients(out), gradients(reference), rtol=1e-5, atol=1e-7
        )
    assert set(runner._compiled_lower_by_mode) == {
        True,
        (True, "neighbor-graph/pme-contact"),
        (True, "neighbor-graph/pme-full_fft"),
    }
    runner.discard_training_graph()
    assert not runner._compiled_lower_by_mode
    assert not runner._compiled_by_structure


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_pme_hessian() -> None:
    """Full Cartesian directions retain the reciprocal charge response and its gradients."""
    from deepmd.pt_expt.execution.graph import (
        forward_hessian,
    )
    from deepmd.pt_expt.utils.amp import (
        MatmulPrecisionPolicy,
    )

    if not mesh_compile_supported(env.DEVICE):
        pytest.skip(f"torch {torch.__version__} does not support compiled PME here")
    model = _periodic_pme_model("les", pme_spacing=4.5).train()
    runner = _CompiledModel(model, _get_model_structure_key(model)).train()
    coord, atype, box = _periodic_case()
    inputs = (
        _tensor(coord[:, :3]),
        _tensor(atype[:, :3], torch.long),
        _tensor(box * 1.5),
    )
    parameters = tuple(model.atomic_model.long_range.parameters())
    with MatmulPrecisionPolicy(False).projected("exact"):
        reference = forward_hessian(model, *inputs)["hessian"]
        actual = forward_hessian(runner, *inputs)["hessian"]
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), parameters),
        torch.autograd.grad(reference.square().sum(), parameters),
    )


@pytest.mark.parametrize(
    ("version", "lower", "topologies", "accepted"),
    [
        ("2.11.0+cpu", "graph", ["all_pairs", "pme_mesh"], False),
        ("2.12.0", "graph", ["all_pairs", "pme_mesh"], True),
        ("2.11.0+cpu", "dpa_canonical", ["all_pairs", "pme_mesh"], True),
        ("2.11.0+cpu", "graph", ["all_pairs"], True),
    ],
)
def test_mesh_freeze_version_guard(
    monkeypatch, version: str, lower: str, topologies: list[str], accepted: bool
) -> None:
    """A .pt2 graph lower that reads the PME mesh freezes from torch 2.12 on."""
    monkeypatch.setattr(torch, "__version__", version)
    metadata = {"lower_input_kind": lower, "topologies": topologies}
    if accepted:
        check_mesh_freeze_torch_version(metadata)
    else:
        with pytest.raises(RuntimeError, match=r"torch >= 2\.12"):
            check_mesh_freeze_torch_version(metadata)


def test_periodic_freeze_checks_the_torch_version(tmp_path, monkeypatch) -> None:
    """The .pt2 freeze of a periodic model stops before AOTInductor where it cannot run."""
    config = _config("les")
    config["long_range"]["periodic"] = True
    model = get_model(config)
    monkeypatch.setattr(serialization, "mesh_freeze_supported", lambda: False)
    with pytest.raises(RuntimeError, match=r"torch >= 2\.12"):
        deserialize_to_file(
            str(tmp_path / "periodic.pt2"),
            {"model": model.serialize(), "model_def_script": config},
            lower_kind="graph",
        )


@pytest.mark.parametrize(
    ("version", "device", "grid_mode", "accepted"),
    [
        ("2.12.0", "cpu", "pme", False),
        ("2.13.0", "cpu", "pme", True),
        ("2.11.0", "cuda", "pme", True),
        ("2.12.0", "cpu", "ragged", True),
    ],
)
def test_mesh_compile_version_guard(
    monkeypatch, version: str, device: str, grid_mode: str, accepted: bool
) -> None:
    """Compiled PME training runs on the CPU from torch 2.13 on, on CUDA throughout."""
    config = _config("les")
    config["long_range"]["periodic"] = True
    config["long_range"]["k_grid_mode"] = grid_mode
    model = get_model(config)
    monkeypatch.setattr(torch, "__version__", version)
    if accepted:
        check_mesh_compile_torch_version(model, torch.device(device))
    else:
        with pytest.raises(RuntimeError, match=r"torch >= 2\.13"):
            check_mesh_compile_torch_version(model, torch.device(device))


def test_periodic_pme_compile_checks_the_torch_version(monkeypatch) -> None:
    """The compiled training trace of a PME model stops where Inductor forms a wrong virial."""
    model = _periodic_pme_model("les")
    monkeypatch.setattr(serialization, "mesh_compile_supported", lambda device: False)
    with pytest.raises(RuntimeError, match=r"torch >= 2\.13"):
        compile_graph(model, None, None, None, None)
