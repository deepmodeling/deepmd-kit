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
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    K_GRID,
    PME_MESH,
    build_pair_graph,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.pt_expt.execution import (
    capabilities,
)
from deepmd.pt_expt.execution.model import (
    ModelExecutor,
)
from deepmd.pt_expt.execution.samples import (
    build_synthetic_topologies,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.pt_expt.export.snapshot import (
    compressed_export_unsupported_reason,
)
from deepmd.pt_expt.kernels import long_range as long_range_kernels
from deepmd.pt_expt.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.pt_expt.model.batch_graph import (
    build_batch_graph,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.graph_lower import (
    CanonicalStatus,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.train.training import (
    model_change_out_bias,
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
OUTPUT_NAMES = ("energy", "force", "virial", "atom_energy", "atom_virial")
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


def _reference_les_hvp(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    probes: torch.Tensor,
) -> torch.Tensor:
    """Project the Cartesian Hessian of a single neutral frame."""
    from deepmd.pt_expt.neighbor.graph_builder import (
        build_neighbor_graph_for_method,
    )

    def energy(positions: torch.Tensor) -> torch.Tensor:
        # Differentiate the neutral LES pair sum in Cartesian coordinates,
        # independently of the long-range topology and edge-force assembly.
        graph = build_neighbor_graph_for_method(
            "dense", positions, atype, None, model.get_rcut(), None
        )
        types = atype.flatten()
        features = model.get_descriptor().call_graph(graph, types).invariant
        local = model.get_fitting_net().call_graph(features, types)["energy"].sum()
        module = model.atomic_model.long_range
        q = module.charge_net.call_graph(features, types)["latent_charge"].flatten()
        q = q - q.mean()
        i, j = torch.triu_indices(q.numel(), q.numel(), offset=1)
        r = torch.linalg.vector_norm(positions[0, i] - positions[0, j], dim=-1)
        kernel = torch.erf(module.kernel.log_alpha.exp() * r) / r
        return local + COULOMB_CONSTANT * (q[i] * q[j] * kernel).sum()

    hessian = torch.autograd.functional.hessian(energy, coord, create_graph=True)
    size = coord.numel()
    projected = hessian.reshape(size, size) @ probes.reshape(size, -1)
    return projected.reshape_as(probes)


def _assert_energy_derivatives(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None = None,
    *,
    force_atol: float,
    virial_atol: float | None = None,
    hessian_atol: float | None = None,
) -> None:
    """Check the derivatives of a single frame by central differences."""
    types = _tensor(atype, torch.int64)
    cell = None if box is None else _tensor(box)
    out = model(_tensor(coord), types, box=cell)
    step = 1e-5
    force_fd = np.empty_like(coord)
    for index in np.ndindex(coord.shape):
        delta = np.zeros_like(coord)
        delta[index] = step
        plus = model(_tensor(coord + delta), types, box=cell)
        minus = model(_tensor(coord - delta), types, box=cell)
        force_fd[index] = (minus["energy"].item() - plus["energy"].item()) / (2 * step)
    assert np.isfinite(force_fd).all() and np.any(force_fd)
    np.testing.assert_allclose(
        out["force"].detach().cpu().numpy(), force_fd, atol=force_atol
    )

    if virial_atol is not None:
        # The strain acts on the positions and lattice together so that
        # the fractional coordinates of a periodic frame remain fixed.
        def energy(strain: np.ndarray) -> float:
            transform = np.eye(3) + strain
            if box is None:
                return model(_tensor(coord @ transform), types)["energy"].item()
            return model(
                _tensor(coord @ transform.T), types, box=_tensor(box @ transform.T)
            )["energy"].item()

        virial_fd = np.empty((3, 3))
        for index in np.ndindex(virial_fd.shape):
            strain = np.zeros((3, 3))
            strain[index] = step
            virial_fd[index] = (energy(-strain) - energy(strain)) / (2 * step)
        np.testing.assert_allclose(
            out["virial"].detach().cpu().numpy().reshape(3, 3),
            virial_fd,
            atol=virial_atol,
        )

    if hessian_atol is None:
        return
    hessian_model = copy.deepcopy(model)
    hessian_model.enable_hessian()
    hessian = hessian_model(_tensor(coord), types, box=cell)["hessian"]
    hessian = hessian.detach().cpu().numpy().reshape(coord.size, coord.size)
    step = 5e-6 if box is None else 1e-5
    hessian_fd = np.empty_like(hessian)
    for index in range(coord.size):
        delta = np.zeros_like(coord)
        delta.flat[index] = step
        plus = model(_tensor(coord + delta), types, box=cell)["force"]
        minus = model(_tensor(coord - delta), types, box=cell)["force"]
        force_change = (minus - plus).detach().cpu().numpy()
        hessian_fd[:, index] = force_change.ravel() / (2 * step)
    np.testing.assert_allclose(hessian, hessian_fd, atol=hessian_atol)
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-10)


def test_bridged_force_matches_finite_differences() -> None:
    """The composition differentiates the complete energy once through the shared graph."""
    config = _config("les", constraint=None)
    # The clamp freezes the separation the descriptor reads below its inner
    # fraction, which would put a kink into the energy along a finite step.
    config.update(type_map=["O", "H"], bridging_method="ZBL", bridging_clamp=None)
    model = get_model(config).to(env.DEVICE).eval()
    rng = np.random.default_rng(5)
    coord = rng.uniform(0.4, 2.2, (1, 4, 3))
    atype = np.array([[0, 1, 0, 1]])
    _assert_energy_derivatives(model, coord, atype, force_atol=1e-8)


@pytest.mark.parametrize(("kernel", "descriptor"), [("les", "dpa4c"), ("sog", "dpa4")])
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


@pytest.mark.parametrize(("kernel", "descriptor"), [("les", "dpa4"), ("sog", "dpa4c")])
def test_force_virial_hessian_match_finite_differences(
    kernel: str, descriptor: str
) -> None:
    """Force, affine-strain virial and Hessian are derivatives of the complete energy."""
    model = _model(kernel, descriptor=descriptor)
    # Atoms within the cutoff of each other make the charges depend on the
    # geometry, so the derivatives hold the response of the charges.
    rng = np.random.default_rng(3)
    coord = rng.uniform(0.0, 2.5, (1, 4, 3))
    atype = np.array([[0, 1, 0, 1]])
    if descriptor == "dpa4":
        # Zero-initialized residuals would make the descriptor edge independent.
        model = _message_sensitive(model)
        displaced = coord.copy()
        displaced[0, 0, 0] += 0.07
        types = _tensor(atype, torch.int64)
        energy = model(_tensor(coord), types)["energy"]
        shift = model(_tensor(displaced), types)["energy"] - energy
        assert shift.abs().item() > 1e-4
    _assert_energy_derivatives(
        model, coord, atype, force_atol=1e-8, virial_atol=1e-8, hessian_atol=1e-6
    )


def test_atomic_reductions_and_padding() -> None:
    """Padded, ragged and individual frames agree on every real atom."""
    model = _model("sog")
    coord, atype = _batch()
    out = model(coord, atype, do_atomic_virial=True)
    torch.testing.assert_close(out["atom_energy"].sum(1), out["energy"])
    torch.testing.assert_close(out["atom_virial"].sum(1), out["virial"])
    assert out["force"][1, 3:].abs().max() == 0
    moved = coord.clone()
    moved[1, 3:] += 50.0
    moved_out = model(moved, atype)
    torch.testing.assert_close(moved_out["energy"], out["energy"], rtol=0, atol=0)

    for frame, nloc in enumerate((6, 3, 5)):
        alone = model(coord[frame : frame + 1, :nloc], atype[frame : frame + 1, :nloc])
        torch.testing.assert_close(alone["energy"][0], out["energy"][frame])
        torch.testing.assert_close(
            alone["force"][0], out["force"][frame, :nloc], atol=1e-12, rtol=0
        )

    keep = atype.reshape(-1) >= 0
    ragged = model.forward_ragged(
        coord.reshape(-1, 3)[keep],
        atype.reshape(-1)[keep],
        torch.tensor([6, 3, 5], device=env.DEVICE),
    )
    torch.testing.assert_close(ragged["energy"], out["energy"])
    torch.testing.assert_close(ragged["force"], out["force"].reshape(-1, 3)[keep])


def test_empty_and_single_atom_frames() -> None:
    """Frames without pairs contribute no long-range energy and stay finite."""
    model = _model("les")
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


def test_pair_exclusion_removes_the_interaction() -> None:
    """The neutral constraint counts atoms even if all their pair terms are excluded."""
    config = _config("les")
    config["pair_exclude_types"] = [[0, 1]]
    model = get_model(config).to(env.DEVICE).eval()
    _set_constant_charges(model, [1.0, -1.0])
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    out = model(coord, atype)
    # Only the two type-0 atoms interact. The neutral constraint shifts the
    # charges (1, 1, -1) of the three atoms to (2/3, 2/3, -4/3).
    charge = 2.0 / 3.0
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
    """Halo nodes invalidate a direct sum and receive no periodic cell virial."""
    from deepmd.pt_expt.neighbor.graph_builder import (
        build_neighbor_graph_for_method,
    )

    model = _periodic_model("les", "pme", constraint=None, pme_spacing=1.0)
    coord = _tensor(np.array([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]]))
    atype = _tensor(np.array([[0, 0, 1]]), torch.int64)
    graph = build_neighbor_graph_for_method(
        "dense", coord, atype, None, model.get_rcut(), None
    )

    def lower(
        positions: torch.Tensor,
        types: torch.Tensor,
        n_local: torch.Tensor,
        box: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_node = types.new_tensor([types.numel()])
        return model.forward_common_lower_graph(
            types,
            n_node,
            n_local,
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            topologies=model.atomic_model.build_topologies(
                positions, n_node, box, atype=types
            ),
            do_atomic_virial=True,
        )

    lower(coord[0], atype[0], graph.n_node)
    with pytest.raises(ValueError, match="n_local == n_node"):
        lower(coord[0], atype[0], graph.n_node - 1)

    # The same isolated atoms with a virtual owned node and a halo image.
    box = _tensor(16.0 * np.eye(3)[None])
    reference = lower(coord[0], atype[0], graph.n_node, box)
    padded = lower(
        torch.cat((coord[0], coord.new_full((2, 3), torch.nan))),
        torch.cat((atype[0], atype.new_tensor([-1, 0]))),
        graph.n_node + 1,
        box,
    )
    atomic = padded["energy_derv_c"]
    assert not atomic[-2:].count_nonzero()
    torch.testing.assert_close(atomic[:-2], reference["energy_derv_c"])
    torch.testing.assert_close(atomic.sum(0), reference["energy_derv_c_redu"][0])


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
        runner = ModelExecutor(model)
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


def test_self_label_bias_adjustment_is_invariant() -> None:
    """Labelling a sample with the model's own energies leaves its bias unchanged."""
    model = _model("les")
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


def test_linear_composition_combines_complete_energies() -> None:
    """A linear composition weights the complete energy of each child.

    The second child is an ordinary model, which reads no topology.
    """
    child = _config("les")
    child["type"] = "standard"
    other = copy.deepcopy(child)
    other.pop("long_range")
    other["descriptor"]["seed"] = 31
    weights = [0.3, 1.4]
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
    children = [model(coord, atype) for model in standalone]
    for name in ("energy", "force"):
        expected = sum(
            weight * child[name]
            for weight, child in zip(weights, children, strict=True)
        )
        torch.testing.assert_close(out[name], expected)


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


def test_shared_les_curvature() -> None:
    """Switching objectives preserves the complete potential and its pullbacks."""
    from deepmd.dpmodel.loss import (
        EnergyLoss,
        PropertyLoss,
    )
    from deepmd.pt_expt.train.multi_task import (
        preprocess_shared_params,
    )
    from deepmd.pt_expt.train.wrapper import (
        ModelWrapper,
    )

    config = _config("les")
    fitting = config["fitting_net"]
    params, links = preprocess_shared_params(
        {
            "type_map": config["type_map"],
            "shared_dict": {
                "body": config["descriptor"],
                "local": fitting,
                "interaction": config["long_range"],
            },
            "descriptor": "body",
            "fitting_net": "local",
            "model_dict": {
                "short": {},
                "full": {"long_range": "interaction"},
                "exact": {"long_range": "interaction"},
                "fd": {"long_range": "interaction"},
                "prop": {"fitting_net": {**fitting, "type": "property", "task_dim": 1}},
            },
        }
    )
    models = {k: get_model(v).cpu() for k, v in params["model_dict"].items()}
    ef = EnergyLoss(starter_learning_rate=1.0, start_pref_e=1.0, start_pref_f=1.0)
    curvature = {
        "starter_learning_rate": 1.0,
        "start_pref_e": 0.0,
        "limit_pref_e": 0.0,
        "start_pref_f": 0.0,
        "limit_pref_f": 0.0,
        "start_pref_h": 1.0,
        "limit_pref_h": 1.0,
    }
    fd = {"method": "finite_difference", "num_probes": 2, "displacement": 1e-5}
    objectives = {
        "short": ef,
        "full": ef,
        "prop": PropertyLoss(1, "property", loss_func="mse"),
        "exact": EnergyLoss(**curvature, hvp={"num_probes": 2}),
        "fd": EnergyLoss(**curvature, hvp=fd),
    }
    wrapper = ModelWrapper(models, objectives).train()
    wrapper.share_params(links, dict.fromkeys(models, 1.0 / len(models)))
    body = set(models["short"].get_descriptor().parameters())
    local = set(models["short"].get_fitting_net().parameters())
    assert body and body == set(models["prop"].get_descriptor().parameters())
    assert body == set(models["full"].get_descriptor().parameters())
    assert local and local == set(models["full"].get_fitting_net().parameters())
    assert local.isdisjoint(models["prop"].get_fitting_net().parameters())
    for key in ("exact", "fd"):
        for name, param in models["full"].named_parameters():
            assert models[key].get_parameter(name) is param, name

    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.82, 0.06, -0.11], [0.2, 1.0, 0.35]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 1]])
    probes = torch.randint(2, (1, 3, 3, 2), generator=torch.Generator().manual_seed(17))
    probes = probes.double() * 2 - 1
    ef_labels = {
        "energy": coord.new_zeros(1, 1),
        "force": torch.zeros_like(coord),
        "find_energy": 1.0,
        "find_force": 1.0,
    }
    hvp_labels = {"hvp_probe": probes, "hvp": 0.25 * probes}
    labels = {
        "short": ef_labels,
        "full": ef_labels,
        "prop": {"property": coord.new_ones(1, 1)},
        "exact": hvp_labels,
        "fd": hvp_labels,
    }
    # The same single-task Cartesian derivative judges both projection methods.
    single = {
        key: copy.deepcopy(models[key]) for key in ("short", "full", "prop", "exact")
    }
    expected = {}
    for key, model in single.items():
        if key == "exact":
            prediction = {"hvp": _reference_les_hvp(model, coord, atype, probes)}
        else:
            prediction = model(coord, atype)
        expected[key], _ = objectives[key](1.0, atype.shape[1], prediction, labels[key])
        expected[key].backward()
    assert single["exact"].atomic_model.long_range.kernel.log_alpha.grad.abs() > 0

    for key in ("short", "full", "exact", "prop", "fd", "full", "short"):
        wrapper.zero_grad(set_to_none=True)
        loss, _, _ = wrapper(coord, atype, label=labels[key], cur_lr=1.0, task_key=key)
        loss.backward()
        ref = "exact" if key == "fd" else key
        tol = 1e-6 if key == "fd" else 1e-10
        torch.testing.assert_close(loss, expected[ref], rtol=tol, atol=0.0)
        active = models[key]
        for param in set(wrapper.parameters()) - set(active.parameters()):
            assert param.grad is None
        for name, param in active.named_parameters():
            target = single[ref].get_parameter(name).grad
            if target is None:
                assert param.grad is None, name
            else:
                assert param.grad is not None, name
                assert (param.grad - target).norm() <= tol * target.norm() + 1e-10, name


def test_constraint_removes_the_common_charge_bias() -> None:
    """A uniform shift of the raw charges of the constrained channel changes nothing.

    The constraint subtracts the mean shift of every frame, so the output bias
    of that channel leaves energy and force unchanged, while that of another
    channel does not.
    """
    model = _model("sog")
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


def test_serialization_round_trip() -> None:
    """The portable record and the state dict preserve the perturbed charge network."""
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP

    model = _model("sog")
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
    rebuilt = _model("sog")
    rebuilt.load_state_dict(model.state_dict())
    torch.testing.assert_close(rebuilt(coord, atype)["force"], expected["force"])

    reference = BaseModelDP.deserialize(record)
    ret = reference.call_common(
        coord.cpu().numpy(), atype.cpu().numpy(), neighbor_graph_method="dense"
    )
    for key, name, shape in (
        ("energy_redu", "energy", (len(atype),)),
        ("energy", "atom_energy", atype.shape),
    ):
        np.testing.assert_allclose(
            ret[key].reshape(shape),
            expected[name].detach().cpu().numpy().reshape(shape),
            rtol=1e-12,
            atol=1e-12,
        )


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


@pytest.mark.parametrize(
    ("kernel", "descriptor", "grid_mode"),
    [("les", "dpa4", None), ("les", "dpa4c", "ragged"), ("sog", "dpa4c", "pme")],
)
def test_checkpoint_inference_matches_direct_forward(
    tmp_path: pathlib.Path, kernel: str, descriptor: str, grid_mode: str | None
) -> None:
    """A checkpoint rebuilds the topology over real atoms for clusters and cells."""
    config = _config(kernel, descriptor=descriptor)
    if grid_mode is None:
        positions, types = _batch(seed=7)
        coord, atype, box = positions.cpu().numpy(), types.cpu().numpy(), None
    else:
        config["long_range"].update(periodic=True, k_grid_mode=grid_mode)
        coord, atype, box = _periodic_case()
    model = get_model(config).to(env.DEVICE).eval()
    if descriptor == "dpa4":
        model = _message_sensitive(model)
    checkpoint = tmp_path / "long_range.pt"
    wrapper = ModelState(model, model_params=config)
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    expected = model(
        _tensor(coord),
        _tensor(atype, torch.int64),
        box=None if box is None else _tensor(box),
        do_atomic_virial=True,
    )
    dp = DeepPot(str(checkpoint), auto_batch_size=False)
    actual = dp.eval(coord, box, atype, atomic=True, mixed_type=True)
    tol = 1e-10 if box is None else 1e-9
    for name, value in zip(OUTPUT_NAMES, actual, strict=True):
        np.testing.assert_allclose(
            value,
            expected[name].detach().cpu().numpy(),
            rtol=tol,
            atol=tol,
            err_msg=name,
        )
    if box is None:
        coord[1, 3:] += 40.0
        moved = dp.eval(coord, None, atype, mixed_type=True)
        np.testing.assert_allclose(moved[0], actual[0], rtol=0, atol=1e-12)


def _freeze(
    path: pathlib.Path, config: dict, model: torch.nn.Module, lower_kind: str
) -> DeepPot:
    deserialize_to_file(
        str(path),
        {"model": model.serialize(), "model_def_script": config},
        do_atomic_virial=True,
        lower_kind=lower_kind,
    )
    return DeepPot(str(path), auto_batch_size=False)


def _assert_frozen_outputs(
    actual: tuple[np.ndarray, ...], expected: dict[str, torch.Tensor]
) -> None:
    for name, value in zip(OUTPUT_NAMES, actual, strict=True):
        np.testing.assert_allclose(
            value,
            expected[name].detach().cpu().numpy().reshape(value.shape),
            rtol=1e-10,
            atol=1e-10,
            err_msg=name,
        )


@pytest.mark.parametrize(
    ("source", "suffix", "atomic"),
    [
        ("neutral", ".pt2", False),
        ("fparam", ".pte", False),
        ("neutral", ".pte", True),
    ],
)
def test_frozen_model_matches_direct_forward(
    tmp_path: pathlib.Path, source: str, suffix: str, atomic: bool
) -> None:
    """A frozen model reads the pair topology as named inputs of any length.

    With ``atomic``, the model reads atomic parameters, which reach the charge
    network, and excludes the pairs of two types, which the deployed pair
    topology omits.
    """
    config = _config("les", constraint={"source": source, "fparam_index": 0})
    frame = {}
    if source == "fparam":
        config["fitting_net"]["numb_fparam"] = 1
        frame["fparam"] = np.array([[1.0], [-0.5], [2.0]])
    if atomic:
        config["fitting_net"]["numb_aparam"] = 1
        config["pair_exclude_types"] = [[0, 1]]
    model = get_model(config).to(env.DEVICE).eval()
    frozen = tmp_path / f"long_range{suffix}"
    dp = _freeze(frozen, config, model, "graph")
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
        _assert_frozen_outputs(actual, expected)


@pytest.mark.parametrize(
    ("kernel", "source", "dtype"),
    [
        ("les", None, torch.float64),
        ("les", "neutral", torch.float32),
        ("sog", "charge_spin", torch.float32),
    ],
)
def test_coordinate_evaluation_matches_pair_graph(
    kernel: str, source: str | None, dtype: torch.dtype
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
    # The compact descriptor supplies float32 features even to a float64 head.
    descriptor = _tensor(
        rng.normal(size=(17, long_range.charge_net.dim_descrpt)), dtype
    )
    atype = _tensor(rng.integers(0, 2, 17), torch.int64)

    with torch.no_grad():
        result = long_range.energy_force_from_coord(
            descriptor, atype, node_mask, n_node, coord
        )
    atom_energy, descriptor_gradient, force, _, _ = result
    assert descriptor_gradient.dtype == descriptor.dtype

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


def _compressible_config(
    kernel: str,
    constraint: dict | None = NEUTRAL,
    *,
    width: int = 32,
    charge: tuple[int, ...] = (16, 16),
) -> dict:
    """A float32 descriptor and two networks of known hidden widths."""
    config = _config(kernel, constraint=constraint)
    config["descriptor"].update(n_radial=8, precision="float32")
    config["fitting_net"].update(
        neuron=[width, width],
        activation_function="silu",
        resnet_dt=False,
        precision="float32",
    )
    config["long_range"]["charge_net"] = {"neuron": list(charge), "seed": 23}
    return config


def _fused_config(
    kernel: str,
    periodic: bool,
    *,
    width: int = 32,
    charge: tuple[int, ...] = (16, 16),
    blocks: int = 1,
) -> dict:
    """A scalar charge projection eligible for the fused operator."""
    config = _compressible_config(
        kernel, NEUTRAL if kernel == "les" else None, width=width, charge=charge
    )
    config["long_range"].update(channels=1, periodic=periodic)
    if kernel == "sog":
        config["long_range"]["kernel"] = {"type": "sog", "n_gaussian": 4}
    if blocks == 2:
        config["descriptor"].update(channels=32, n_blocks=2, rcut=[3.0, 2.5])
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


@pytest.mark.parametrize(
    ("kernel", "blocks", "periodic", "bridged"),
    [
        ("les", 1, False, False),  # Folded total charge, switched twice.
        ("sog", 1, False, True),  # Three channels and ZBL require the graph lower.
        ("sog", 1, True, False),  # Composed readout on the mesh and on a cluster.
        ("les", 2, True, True),  # Fused bridge and message passing on the mesh.
        ("sog", 2, False, False),  # Scalar SOG projection through both blocks.
    ],
)
def test_compressed_frozen_model_matches_uncompressed(
    tmp_path: pathlib.Path, kernel: str, blocks: int, periodic: bool, bridged: bool
) -> None:
    """Compression preserves the pair and learned contributions and their derivatives."""
    if (
        periodic
        and env.DEVICE.type != "cuda"
        and not capabilities.mesh_freeze_supported()
    ):
        pytest.skip(f"torch {torch.__version__} cannot package the mesh evaluation")
    states: list[list[float] | None] = [None]
    if blocks == 2:
        config = _fused_config(kernel, periodic, blocks=2)
    elif kernel == "les":
        config = _compressible_config(kernel, {"source": "charge_spin"})
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
        states = [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]]
    else:
        config = _compressible_config(kernel, constraint=None)
        config["long_range"]["periodic"] = periodic
    if bridged:
        config.update(type_map=["O", "H"], bridging_method="ZBL")
    composed = config["long_range"]["channels"] > 1
    model = _perturbed_model(config)
    reference = copy.deepcopy(model)
    if periodic:
        reference.atomic_model.fused_decomposition()[0].long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    dp = _freeze(tmp_path / "compressed.pt2", config, model, "auto")
    # The composition needs source CSR and cannot include an analytical pair term.
    canonical = env.DEVICE.type == "cuda" and not (bridged and composed)
    metadata = dp.deep_eval.metadata
    assert metadata["lower_input_kind"] == ("dpa_canonical" if canonical else "graph")
    if canonical:
        assert metadata["canonical_requires_source_csr"] is composed

    rng = np.random.default_rng(3)
    box = np.array([[[12.0, 0.0, 0.0], [0.8, 11.0, 0.0], [-0.5, 0.6, 13.0]]])
    cluster = rng.uniform(0.0, 7.0, (1, 40, 3)) + 100.0
    atype = rng.integers(0, 2, (1, 40))
    samples = [(cluster, None, state) for state in states]
    if periodic:
        positions = rng.uniform(0.0, 1.0, (1, 40, 3)) @ box[0]
        samples.append((positions, box, None))

    # The charged cluster on the graph lower amplifies the tabulation error.
    tolerance = 5e-4 if blocks == 1 and not periodic and not canonical else 2e-5
    for coord, cell, state in samples:
        condition = {} if state is None else {"charge_spin": np.array([state])}
        expected = reference(
            _tensor(coord),
            _tensor(atype, torch.int64),
            box=None if cell is None else _tensor(cell),
            do_atomic_virial=True,
            **{key: _tensor(value) for key, value in condition.items()},
        )
        actual = dp.eval(coord, cell, atype, atomic=True, **condition)
        for name, value in zip(OUTPUT_NAMES, actual, strict=True):
            target = expected[name].detach().cpu().numpy().reshape(value.shape)
            scale = np.abs(target).max()
            if blocks == 2 and name == "energy":
                # Atomic energies of opposite signs can cancel in the frame sum.
                scale = expected["atom_energy"].detach().abs().sum().item()
            error = np.abs(value - target).max()
            assert error <= tolerance * scale + 1e-5, (name, state, error, scale)
    if periodic:
        with pytest.raises((ValueError, RuntimeError), match=r"no volume|singular"):
            dp.eval(positions, np.zeros((1, 9)), atype)


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical path is CUDA only"
)
def test_compressed_model_requires_fused_long_range(tmp_path: pathlib.Path) -> None:
    """A three-channel SOG projection cannot use the fused two-block readout."""
    config = _fused_config("sog", periodic=False, blocks=2)
    config["long_range"]["channels"] = 3
    reason = "fused long-range operator"
    model = get_model(config).to(env.DEVICE).eval()
    assert resolve_canonical_lower(model).status is not CanonicalStatus.REJECTED
    route = resolve_canonical_lower(model, as_compressed=True)
    assert route.status is CanonicalStatus.REJECTED
    assert route.reason is not None and reason in route.reason
    model.atomic_model.enable_compression(0.5)
    with pytest.raises(ValueError, match=reason):
        deserialize_to_file(
            str(tmp_path / "three_channels.pt2"),
            {"model": model.serialize(), "model_def_script": config},
            lower_kind="auto",
        )


@pytest.mark.parametrize(
    ("kernel", "channels", "charge_state"),
    [("les", 1, False), ("sog", 3, False), ("les", 1, True)],
)
def test_a_freeze_judges_a_long_range_model_as_compressed(
    monkeypatch: pytest.MonkeyPatch,
    kernel: str,
    channels: int,
    charge_state: bool,
) -> None:
    """The CUDA deployment check anticipates the folded charge state and readout.

    A second block requires fused force assembly. The scalar projection is
    supported, including a charge constraint folded by compression. Three
    channels require the composed readout, which only serves a single block.
    """
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    monkeypatch.setattr(long_range_kernels, "op_available", lambda: True)
    config = _fused_config(kernel, periodic=False, blocks=2)
    config["long_range"]["channels"] = channels
    if charge_state:
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
        config["long_range"]["charge_constraint"] = {"source": "charge_spin"}
    model = get_model(config).to("cpu").eval()
    target = torch.device("cuda")
    initial = resolve_canonical_lower(model, device=target)
    assert initial.status is not CanonicalStatus.REJECTED
    before = compressed_export_unsupported_reason(model, device=target)
    model.atomic_model.enable_compression(0.5)
    after = resolve_canonical_lower(model, device=target)
    if channels == 1:
        assert before is None
        assert after.readout is ReadoutMode.FUSED
    else:
        assert before is not None and "fused long-range operator" in before
        assert after.status is CanonicalStatus.REJECTED and after.reason == before


# The layouts of the fused parity test: the width of the energy fitting and the
# hidden layers of the charge network, which select the per-layer kernels at
# widths of 32 and 16 and the fused network at widths of 96 and 64, and the
# frames of the batch.
FUSED_LAYOUTS = {
    "per_layer": {"width": 32, "charge": (16, 16, 16), "frames": 2},
    "fused": {"width": 96, "charge": (64, 64), "frames": 1},
}


def _check_fitting_layout(
    model: torch.nn.Module, nodes: int, tile: int, layout: str
) -> None:
    """Both fitting networks must take the expected route for full and tail tiles."""
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )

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


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical lower is CUDA only"
)
@pytest.mark.parametrize(
    ("kernel", "tile", "layout"),
    [
        ("les", 0, "per_layer"),
        ("sog", 16, "per_layer"),
        ("les", 16, "fused"),
        ("sog", 0, "fused"),
    ],
)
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
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
        attach_edge_csr,
    )
    from deepmd.pt_expt.neighbor.canonical_graph import (
        BorderPlan,
        canonical_graph_from_neighbor_graph,
    )

    shape = FUSED_LAYOUTS[layout]
    model = _perturbed_model(
        _fused_config(
            kernel,
            periodic=True,
            width=shape["width"],
            charge=shape["charge"],
            blocks=2,
        )
    )
    model.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    owned, side = 40, 8.0
    _check_fitting_layout(model, owned, tile, layout)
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


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_matches_eager() -> None:
    """The compiled graph lower evaluates the complete model, train and eval.

    In training the gradient of an energy and force loss, whose force part is
    a second-order derivative of the energy, reaches the long-range
    parameters as in eager execution.
    """
    model = _model("les")
    coord, atype = _batch()
    parameters = list(model.atomic_model.long_range.parameters())

    def loss(out: dict) -> torch.Tensor:
        return out["energy"].square().sum() + out["force"].square().sum()

    compiled = ModelExecutor(model, compile_eval=True)
    for training in (True, False):
        model.train(training)
        reference = model(coord, atype)
        result = compiled(coord, atype)
        assert result["energy"].requires_grad == training
        torch.testing.assert_close(result["energy"], reference["energy"])
        torch.testing.assert_close(result["force"], reference["force"])
        torch.testing.assert_close(result["virial"], reference["virial"])
        if training:
            expected = torch.autograd.grad(loss(reference), parameters)
            actual = torch.autograd.grad(loss(result), parameters)
            for expected_grad, actual_grad in zip(expected, actual, strict=True):
                torch.testing.assert_close(actual_grad, expected_grad)

    # A bias replacement must reach the retained evaluation graph immediately.
    compiled.discard_training_graph()
    assert len(compiled._graphs) == 1
    model.atomic_model.set_out_bias(model.atomic_model.out_bias + 1.0)
    shifted = compiled(coord, atype)
    delta = (atype >= 0).sum(dim=1, keepdim=True)
    torch.testing.assert_close(shifted["energy"], result["energy"] + delta)
    torch.testing.assert_close(shifted["force"], result["force"])


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_long_range_partial_derivatives() -> None:
    """One graph differentiates the live parameters and all node features across sizes."""
    from deepmd.pt_expt.execution.compiler import (
        CompiledRegion,
    )
    from deepmd.pt_expt.execution.long_range import (
        prepare_long_range,
    )
    from deepmd.pt_expt.model.edge_transform_output import (
        releaf_topologies,
    )

    model = _model("sog").train()
    learned = model.atomic_model
    parameters = tuple(learned.long_range.parameters())
    compiler = CompiledRegion(model)
    coord, atype = _batch()
    for positions in (coord[:1], coord):
        size = positions.shape[0]
        graph, types, index = build_batch_graph(
            model, "dense", positions, atype[:size], None, None
        )
        topology = learned.build_topologies(
            positions.reshape(-1, 3)[index], graph.n_node, None, atype=types
        )
        conditions = (
            learned,
            graph,
            types,
            types >= 0,
            None,
            None,
            None,
            releaf_topologies(topology),
        )
        batch = prepare_long_range(*conditions)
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
        actual = prepare_long_range(*conditions, compiler=compiler).evaluate(*args)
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
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    with pytest.raises(ValueError, match=ALL_PAIRS):
        model.atomic_model.forward_common_atomic_graph(batch.graph, batch.atype)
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


# ---------------------------------------------------------------------------
# Periodic (k-space) evaluation
# ---------------------------------------------------------------------------


def _periodic_model(
    kernel: str,
    mode: str = "ragged",
    *,
    boxes: np.ndarray | None = None,
    descriptor: str = "dpa4c",
    constraint: dict | None = NEUTRAL,
    **options: object,
) -> torch.nn.Module:
    """Build the periodic model and size a fixed grid from the supplied cells."""
    config = _config(kernel, constraint=constraint, descriptor=descriptor)
    config["long_range"].update(periodic=True, k_grid_mode=mode, **options)
    model = get_model(config).to(env.DEVICE).eval()
    if mode == "fixed" and boxes is not None:
        cells = torch.as_tensor(boxes, dtype=torch.float64).reshape(-1, 9)
        model.atomic_model.long_range.compute_input_stats([{"box": cells}])
    return model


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
    bounds: np.ndarray | None = None,
) -> float:
    """Independent k-space evaluation of the periodic long-range energy, in eV.

    E = k_e [ 1/(2V) sum_{k != 0} K_hat(k) |rho(k)|^2 - K(0)/2 sum_i |q_i|^2 ],
    truncated where the weight of the slowest-decaying mode falls below
    ``tolerance`` or at the integer bounds of a fixed grid.
    """
    rec = 2.0 * np.pi * np.linalg.inv(box)  # columns g_d: k(n) = rec @ n
    if kernel == "les":
        k_max = 2.0 * 0.8 * np.sqrt(np.log(1.0 / tolerance))
    else:
        k_max = np.sqrt(2.0 * np.log(1.0 / tolerance)) / 0.8
    if bounds is None:
        bounds = np.ceil(k_max * np.linalg.norm(box, axis=1) / (2 * np.pi)).astype(int)
    grids = np.meshgrid(
        *[np.arange(-n, n + 1, dtype=float) for n in bounds], indexing="ij"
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


@pytest.mark.parametrize(
    ("kernel", "mode", "descriptor", "tolerance"),
    [
        ("les", "ragged", "dpa4", 1e-4),
        ("sog", "ragged", "dpa4c", None),
        ("les", "pme", "dpa4c", None),
        ("sog", "pme", "dpa4c", None),
    ],
)
def test_periodic_energy_matches_kspace_reference(
    kernel: str, mode: str, descriptor: str, tolerance: float | None
) -> None:
    """A fixed charge distribution recovers the reciprocal sum on a skew cell."""
    options = {} if tolerance is None else {"kspace_tolerance": tolerance}
    model = _periodic_model(
        kernel, mode, constraint=None, descriptor=descriptor, **options
    )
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
    # The default mesh approximates the explicit sum to a few parts per million.
    rtol, atol = (1e-5, 0.0) if mode == "pme" else (1e-9, 1e-9)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        out["atom_energy"].sum().item(), expected, rtol=rtol, atol=atol
    )


def test_periodic_force_virial_hessian_match_finite_differences() -> None:
    """The full reciprocal sum differentiates through the charges and the cell."""
    _assert_energy_derivatives(
        _periodic_model("les"),
        *_periodic_case(),
        force_atol=1e-6,
        virial_atol=1e-5,
        hessian_atol=1e-4,
    )


def test_periodic_pme_force_virial_match_finite_differences() -> None:
    """The mesh strain derivative includes the cell dependence of the PME sum."""
    _assert_energy_derivatives(
        _periodic_model("sog", "pme"),
        *_periodic_case(),
        force_atol=1e-5,
        virial_atol=1e-4,
    )


@pytest.mark.parametrize("grid_mode", ["ragged", "pme"])
def test_trace_samples_give_every_axis_its_own_length(grid_mode: str) -> None:
    """No two dynamic axes of the trace-time topologies share a length, nor take 2 or 3."""
    model = _periodic_model("les", grid_mode)
    nframes, n_node, n_pair = 5, 7, 11
    topologies = build_synthetic_topologies(
        tuple(model.atomic_model.required_topologies()),
        n_node,
        n_pair,
        dtype=torch.float64,
        device=env.DEVICE,
        nframes=nframes,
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


def _assert_periodic_training(
    model: torch.nn.Module,
    runner: ModelExecutor,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
) -> None:
    """Compare periodic predictions and long-range gradients of a joint loss."""
    reference = model(coord, atype, box=box)
    out = runner(coord, atype, box=box)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(out[key], reference[key], rtol=1e-6, atol=1e-8)

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        loss = (
            result["energy"].square().sum()
            + result["force"].square().sum()
            + result["virial"].square().sum()
        )
        parameters = tuple(model.atomic_model.long_range.parameters())
        return torch.autograd.grad(loss, parameters)

    torch.testing.assert_close(
        gradients(out), gradients(reference), rtol=1e-5, atol=1e-7
    )


@pytest.mark.parametrize(("kernel", "mode"), [("les", "fixed"), ("sog", "ragged")])
@REQUIRES_SUPPORTED_COMPILE
def test_periodic_compiled_matches_eager(kernel: str, mode: str) -> None:
    """The compiled graph lower evaluates the explicit grid like eager execution."""
    coord, atype, box = _periodic_case()
    model = _periodic_model(kernel, mode, boxes=box).train()
    _assert_periodic_training(
        model,
        ModelExecutor(model),
        _tensor(coord),
        _tensor(atype, torch.int64),
        _tensor(box),
    )


def _mixed_cells(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two frames with a translated cluster in a scaled second cell."""
    coord, atype, box = _periodic_case()
    return (
        np.concatenate([coord, coord + 0.1]),
        np.concatenate([atype, atype]),
        np.concatenate([box, scale * box]),
    )


def _assert_frame_energies(
    model: torch.nn.Module,
    coord: torch.Tensor,
    types: torch.Tensor,
    box: torch.Tensor,
    rtol: float,
) -> None:
    batched = model(coord, types, box=box)
    for index in range(len(types)):
        frame = slice(index, index + 1)
        alone = model(coord[frame], types[frame], box=box[frame])
        torch.testing.assert_close(
            alone["energy"][0], batched["energy"][index], rtol=rtol, atol=1e-10
        )


@pytest.mark.parametrize(
    ("kernel", "mode"),
    [("sog", "ragged"), ("les", "fixed"), ("sog", "pme")],
)
def test_periodic_frames_are_independent(kernel: str, mode: str) -> None:
    """Empty frames contribute neither physical outputs nor parameter gradients."""
    coord, atype, box = _mixed_cells(1.1)
    options = {"pme_spacing": 2.0} if mode == "pme" else {}
    model = _periodic_model(kernel, mode, boxes=box, **options)
    positions, types, cells = _tensor(coord), _tensor(atype, torch.int64), _tensor(box)
    _assert_frame_energies(model, positions, types, cells, rtol=1e-10)

    model.train()
    empty = torch.full_like(types, -1)
    mixed = torch.cat((types[:1], empty[1:]))
    for cell in (None, cells):
        for batch in (mixed, empty):
            model.zero_grad(set_to_none=True)
            out = model(positions, batch, box=cell)
            fields = [out[k] for k in ("energy", "atom_energy", "force", "virial")]
            for value in fields:
                assert not value[1].count_nonzero()
            sum(value.sum() for value in fields).backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(g.isfinite().all() for g in grads)
            if batch is empty:
                assert all(not t.count_nonzero() for t in (*fields, *grads))


@pytest.mark.parametrize(
    ("kernel", "mode"), [("les", "ragged"), ("sog", "fixed"), ("les", "pme")]
)
def test_periodic_serialization_round_trip(kernel: str, mode: str) -> None:
    """The portable record preserves the topology and the energy of each grid mode."""
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP

    coord, atype, box = _periodic_case()
    options = {"pme_order": 6} if mode == "pme" else {}
    model = _periodic_model(kernel, mode, boxes=box, **options)
    topologies = (ALL_PAIRS, PME_MESH if mode == "pme" else K_GRID)
    assert model.atomic_model.required_topologies() == topologies
    record = model.serialize()
    assert record["long_range"]["periodic"] is True
    assert record["long_range"]["k_grid_mode"] == mode
    if mode == "fixed":
        assert "k_grid_bounds" in record["long_range"]
    if mode == "pme":
        assert record["long_range"]["pme_order"] == 6
    reference = BaseModelDP.deserialize(record)
    assert reference.atomic_model.required_topologies() == topologies
    assert reference.atomic_model.long_range.k_grid_mode == mode
    expected = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(box))
    ret = reference.call_common(coord, atype, box, neighbor_graph_method="dense")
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


@pytest.mark.parametrize(
    ("descriptor", "kernel", "grid_mode", "suffix"),
    [
        ("dpa4", "les", "ragged", ".pt2"),
        ("dpa4c", "sog", "pme", ".pte"),
        ("dpa4c", "sog", "fixed", ".pt2"),
    ],
)
def test_periodic_frozen_model_matches_mesh_evaluation(
    tmp_path, descriptor: str, kernel: str, grid_mode: str, suffix: str
) -> None:
    """A frozen periodic model evaluates every periodic frame on the mesh of its cell.

    Whatever its training mode, the frozen model reads the mesh of the cells
    of a batch as inputs of dynamic size, and matches the model evaluated on
    the mesh; a batch without a cell keeps the direct sum.
    """
    if suffix == ".pt2" and not capabilities.mesh_freeze_supported():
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
    dp = _freeze(frozen, config, model, "graph")
    assert dp.deep_eval.metadata["topologies"] == ["all_pairs", "pme_mesh"]
    mesh_model = copy.deepcopy(model)
    mesh_model.atomic_model.long_range.use_mesh_evaluation()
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
        _assert_frozen_outputs(actual, expected)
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


def _canonical_inputs(
    model: torch.nn.Module,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
) -> tuple:
    """The compact canonical graph of the frames, as one rank builds it, and the node inputs of the module."""
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
        build_neighbor_graph,
    )
    from deepmd.pt_expt.neighbor.canonical_graph import (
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


@pytest.mark.skipif(
    env.DEVICE.type != "cuda", reason="the compact canonical lower is CUDA only"
)
@pytest.mark.parametrize(
    ("kernel", "periodic", "layout", "tile"),
    [
        ("les", False, "per_layer", 0),
        ("les", True, "per_layer", 16),
        ("sog", False, "per_layer", 16),
        ("sog", True, "per_layer", 0),
        ("les", False, "fused", 16),
        ("sog", True, "fused", 0),
    ],
)
def test_fused_operator_matches_composition(
    monkeypatch,
    kernel: str,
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
    shape = FUSED_LAYOUTS[layout]
    monkeypatch.setenv("DP_NODE_TILE", str(tile))
    model = _perturbed_model(
        _fused_config(kernel, periodic, width=shape["width"], charge=shape["charge"])
    )
    if periodic:
        model.atomic_model.long_range.use_mesh_evaluation()
    model.atomic_model.enable_compression(0.5)
    assert resolve_canonical_lower(model).readout is ReadoutMode.FUSED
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
    _check_fitting_layout(model, atype_t.shape[0], tile, layout)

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
            patch.setattr(dpa4c_canonical, "long_range_op_available", lambda: False)
            assert resolve_canonical_lower(model).readout is ReadoutMode.COMPOSED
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

    model = _perturbed_model(_compressible_config("les", width=96, charge=(64, 64)))
    model.atomic_model.enable_compression(0.5)
    route = resolve_canonical_lower(model, device=env.DEVICE)
    device = route.device.index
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
        workload = fitting_routes._workload(route)
        key = (workload, fitting_routes.network_key(charge_net))
        table = (ROUTE_TABLE_MAGIC, *fingerprint, 1, measured)
        fitting_routes._ROUTE_TABLES[key] = table
        energy_routes, charge_routes = fitting_routes.fitting_routes(route)
        assert not energy_routes and charge_routes == list(table)
        tables.append(("charge-measured", measured, energy_routes, charge_routes))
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

    config = _compressible_config("les", width=96, charge=(charge_width, charge_width))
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
    monkeypatch.setenv("DP_NODE_TILE", "512")
    route = resolve_canonical_lower(model, device=env.DEVICE)
    fitting_routes.tune_fitting_routes(model, 0, env.DEVICE, route=route)
    workload = fitting_routes._workload(route)
    assert workload.largest == 512
    assert set(tables) == {(workload, energy_key), (workload, charge_key)}
    assert sorted(measured) == sorted({96, charge_width})
    assert all(fitting_routes.fitting_routes(route))
    monkeypatch.setenv("DP_NODE_TILE", "1024")
    assert fitting_routes.fitting_routes(route) == [[], []]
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
    from deepmd.pt_expt.export.metadata import (
        archive_metadata,
    )
    from deepmd.pt_expt.neighbor.canonical_graph import (
        CANONICAL_LOWER_KIND,
    )

    config = _compressible_config("les")
    config["long_range"]["charge_net"]["precision"] = "float32"
    model = get_model(config).to("cpu").eval()
    model.atomic_model.enable_compression(0.5)
    monkeypatch.setattr(long_range_kernels, "op_available", lambda: True)

    target = torch.device("cuda")
    for fused_available in (True, False):
        monkeypatch.setattr(
            dpa4c_canonical,
            "operator_available",
            lambda name, fused_available=fused_available: (
                fused_available
                or name != "dpa4c_canonical_compress_long_range_energy_force"
            ),
        )
        assert dpa4c_canonical.op_available()
        assert dpa4c_canonical.long_range_op_available() is fused_available
        route = resolve_canonical_lower(model, device=target)
        assert route.status is CanonicalStatus.SELECTED
        assert route.evaluator == "dpa4c"
        assert route.readout is (
            ReadoutMode.FUSED if fused_available else ReadoutMode.COMPOSED
        )
        assert route.requires_source_csr is (not fused_available)
        metadata = archive_metadata(
            model,
            lower_kind=CANONICAL_LOWER_KIND,
            canonical_route=route,
        )
        assert metadata["canonical_requires_source_csr"] is (not fused_available)


# ---------------------------------------------------------------------------
# Periodic fixed k-grid mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_fixed_grid_matches_ragged(kernel: str) -> None:
    """A masked shared grid reproduces per-cell sums and finite force-loss gradients."""
    coord, atype, box = _mixed_cells(1.4)
    ragged = _periodic_model(kernel)
    fixed = _periodic_model(kernel, "fixed", boxes=box)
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
    # Masked points must not propagate the singular kernel transform.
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


def test_periodic_fixed_grid_truncates_oversized_cells() -> None:
    """An oversized cell retains only the modes inside the integer grid bounds."""
    coord, atype, box = _periodic_case()
    model = _periodic_model("les", "fixed", boxes=box, constraint=None)
    _set_constant_charges(model, [1.0, -0.5])
    big_box = box * 3.0
    with pytest.warns(UserWarning, match="truncated"):
        out = model(_tensor(coord), _tensor(atype, torch.int64), box=_tensor(big_box))
    bounds = model.atomic_model.long_range.k_grid_bounds.detach().cpu().numpy()
    charge = np.array([1.0, -0.5, 1.0, -0.5, -0.5, 1.0])[:, None]
    expected = _kspace_reference(coord[0], charge, big_box[0], "les", bounds=bounds)
    np.testing.assert_allclose(out["energy"].item(), expected, rtol=1e-9, atol=1e-9)


def test_periodic_fixed_grid_restores_from_state_dict() -> None:
    """A checkpoint sizes the fixed grid of a model without input statistics."""
    coord, atype, box = _periodic_case()
    model = _periodic_model("sog", "fixed", boxes=box)
    restored = _periodic_model("sog", "fixed")
    args = (_tensor(coord), _tensor(atype, torch.int64))
    with pytest.raises(ValueError, match="not sized yet"):
        restored(*args, box=_tensor(box))
    restored.load_state_dict(model.state_dict())
    expected = model(*args, box=_tensor(box))
    got = restored(*args, box=_tensor(box))
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(got[key], expected[key], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Periodic decoupled k grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_periodic_decoupled_grid_ignores_kernel_drift(kernel: str) -> None:
    """A decoupled model selects the k points with the initial kernel but
    evaluates them with the live one: the drift moves the energy, not the grid.
    """
    model = _periodic_model(kernel, decouple_k_grid=True)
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


def test_periodic_pme_frames_are_independent() -> None:
    """The larger cell refines the shared mesh within the PME accuracy."""
    model = _periodic_model("sog", "pme")
    for scale, rtol in ((1.0, 1e-10), (1.3, 1e-6)):
        coord, atype, box = _mixed_cells(scale)
        _assert_frame_energies(
            model, _tensor(coord), _tensor(atype, torch.int64), _tensor(box), rtol
        )


def test_periodic_pme_serves_non_periodic_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A minimal mesh skips interpolation but retains real cells' self terms."""
    from deepmd.dpmodel.long_range import (
        reciprocal,
    )

    def unexpected_stencil(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A mesh without spectral modes needs no stencil")

    model = _periodic_model("les", "pme")
    plain = _model("les")
    plain.load_state_dict(model.state_dict())
    coord, atype = _batch()
    monkeypatch.setattr(reciprocal, "_stencil", unexpected_stencil)
    mesh_out = model(coord, atype)
    plain_out = plain(coord, atype)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(mesh_out[key], plain_out[key])

    # A wide Gaussian leaves only the self correction in this cell.
    with torch.no_grad():
        model.atomic_model.long_range.kernel.log_alpha.fill_(np.log(0.03))
    explicit = _periodic_model("les")
    explicit.load_state_dict(model.state_dict())
    coord, atype, box = _periodic_case()
    inputs = (_tensor(coord), _tensor(atype, torch.int64))
    expected = explicit(*inputs, box=_tensor(box))
    periodic = model(*inputs, box=_tensor(box))
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(periodic[key], expected[key])

    # A real 2x2x2 mesh retains the self-energy gradients through all three terms.
    def gradients(
        candidate: torch.nn.Module, energy: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        atomic = candidate.atomic_model
        return torch.autograd.grad(
            energy.sum(),
            (
                next(atomic.long_range.charge_net.parameters()),
                next(atomic.long_range.kernel.parameters()),
                next(atomic.descriptor.parameters()),
            ),
        )

    pme_grads = gradients(model, periodic["energy"])
    torch.testing.assert_close(pme_grads, gradients(explicit, expected["energy"]))
    for grad in pme_grads[:2]:
        assert torch.count_nonzero(grad) > 0

    # Missing declared reciprocal topology must raise instead of silently
    # dropping the periodic contribution.
    flat_c = inputs[0].reshape(-1, 3)
    flat_a = inputs[1].reshape(-1)
    n_node = torch.tensor([flat_a.shape[0]], dtype=torch.int64, device=env.DEVICE)
    full_topos = model.atomic_model.build_topologies(
        flat_c, n_node, _tensor(box), atype=flat_a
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


@REQUIRES_SUPPORTED_COMPILE
def test_periodic_pme_compiled_matches_eager() -> None:
    """PME training preserves the energy derivatives and force-loss gradients."""
    if not capabilities.mesh_compile_supported(env.DEVICE):
        pytest.skip(f"torch {torch.__version__} miscompiles the mesh virial here")
    model = _periodic_model("sog", "pme", pme_spacing=4.5).train()
    coord, atype, _ = _periodic_case()
    coord_t = _tensor(coord)
    atype_t = _tensor(atype, torch.int64)
    box_normal = _tensor(np.diag([24.0, 24.0, 24.0])[None])
    box_2x2x2 = _tensor(np.diag([7.2, 7.2, 7.2])[None])
    box_4x4x2 = _tensor(np.diag([15.0, 15.0, 7.2])[None])
    runner = ModelExecutor(model)

    # A final axis of two occurs in both self-only and spectral meshes.
    for cell in (None, box_normal, box_2x2x2, box_4x4x2, None):
        _assert_periodic_training(model, runner, coord_t, atype_t, cell)
    assert len(runner._graphs) == 3
    runner.discard_training_graph()
    assert not runner._graphs


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_pme_hessian() -> None:
    """Full Cartesian directions retain the reciprocal charge response and its gradients."""
    from deepmd.pt_expt.execution.graph import (
        forward_graph,
    )
    from deepmd.pt_expt.runtime.precision import (
        MatmulPrecisionPolicy,
    )

    if not capabilities.mesh_compile_supported(env.DEVICE):
        pytest.skip(f"torch {torch.__version__} does not support compiled PME here")
    model = _periodic_model("les", "pme", pme_spacing=4.5).train()
    runner = ModelExecutor(model)
    coord, atype, box = _periodic_case()
    inputs = (
        _tensor(coord[:, :3]),
        _tensor(atype[:, :3], torch.long),
        _tensor(box * 1.5),
    )
    parameters = tuple(model.atomic_model.long_range.parameters())
    with MatmulPrecisionPolicy(False).projected("exact"):
        reference = forward_graph(model, *inputs, compute_hessian=True)["hessian"]
        actual = runner(*inputs, compute_hessian=True)["hessian"]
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
        capabilities.check_mesh_freeze_torch_version(metadata)
    else:
        with pytest.raises(RuntimeError, match=r"torch >= 2\.12"):
            capabilities.check_mesh_freeze_torch_version(metadata)


def test_periodic_freeze_checks_the_torch_version(tmp_path, monkeypatch) -> None:
    """The .pt2 freeze of a periodic model stops before AOTInductor where it cannot run."""
    config = _config("les")
    config["long_range"]["periodic"] = True
    model = get_model(config)
    monkeypatch.setattr(capabilities, "mesh_freeze_supported", lambda: False)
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
        capabilities.check_mesh_compile_torch_version(model, torch.device(device))
    else:
        with pytest.raises(RuntimeError, match=r"torch >= 2\.13"):
            capabilities.check_mesh_compile_torch_version(model, torch.device(device))


def test_periodic_pme_compile_checks_the_torch_version(monkeypatch) -> None:
    """The compiled training trace of a PME model stops where Inductor forms a wrong virial."""
    model = _periodic_model("les", "pme").train()
    coord, atype, box = _periodic_case()
    runner = ModelExecutor(model)
    monkeypatch.setattr(capabilities, "mesh_compile_supported", lambda device: False)
    with pytest.raises(RuntimeError, match=r"torch >= 2\.13"):
        runner(_tensor(coord), _tensor(atype, torch.int64), _tensor(box))
