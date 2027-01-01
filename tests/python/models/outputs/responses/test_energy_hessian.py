# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check scalar and multicomponent energy Hessians against central differences."""

import typing
from collections.abc import (
    Callable,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    OutputVariableCategory,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa3 import (
    deployment_config,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)

dtype = torch.float64


@pytest.mark.parametrize("family", ["dpa3", "dpa4"])
def test_noninteracting_energy(family: str) -> None:
    """Without any geometric updates a scalar readout is constant in position."""
    if family == "dpa3":
        config = deployment_config()
        config["descriptor"]["repflow"]["nlayers"] = 0
    else:
        config = dpa4_model_config()
        config["descriptor"].update(n_blocks=0, use_env_seed=False)
    model = build(config).to(default_device())
    coord = torch.zeros(2, 2, 3, dtype=dtype, device=default_device())
    coord[:, 1, 0] = torch.arange(1, 3, device=default_device())
    atype = torch.tensor([[0, 1], [0, 1]], device=default_device())
    result = forward_graph(
        model, coord, atype, do_atomic_virial=True, compute_hessian=True
    )
    torch.testing.assert_close(result["energy"][0], result["energy"][1])
    for name in ("force", "virial", "atom_virial", "hessian"):
        assert not torch.count_nonzero(result[name])


def finite_hessian(
    energy: Callable[[np.ndarray], np.ndarray], x: np.ndarray, nv: int, delta: float
) -> np.ndarray:
    """Apply the four-point energy stencil once per symmetric pair of axes."""
    i, j = np.triu_indices(x.size)
    steps = delta * np.eye(x.size)
    diagonal = steps[i] + steps[j]
    opposite = steps[i] - steps[j]
    offsets = np.concatenate((diagonal, -diagonal, opposite, -opposite))
    pp, mm, pm, mp = np.split(energy(x + offsets), 4)
    hessian = np.empty((nv, x.size, x.size))
    hessian[:, i, j] = hessian[:, j, i] = (pp + mm - pm - mp).T / (4 * delta**2)
    return hessian


class TestHessianModel:
    nf = 2
    nloc = 3
    rcut = 4.0
    rcut_smth = 3.0
    sel: typing.ClassVar[list[int]] = [10, 10]
    nt = 2

    def _build_model(self, nv: int) -> EnergyModel:
        type_map = ["foo", "bar"]
        descriptor = DescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
            neuron=[2, 4, 8],
            axis_neuron=2,
            seed=2,
        )
        fitting = InvarFitting(
            "energy",
            self.nt,
            descriptor.get_dim_out(),
            nv,
            mixed_types=descriptor.mixed_types(),
            numb_fparam=2,
            numb_aparam=3,
            neuron=[4, 4, 4],
            seed=3,
        )
        return EnergyModel(descriptor, fitting, type_map=type_map).to(default_device())

    @pytest.mark.parametrize("nv", [1, 2])  # number of energy components
    def test_hessian(self, nv: int) -> None:
        """Compare the Cartesian Hessian with central differences of the same energy."""
        model = self._build_model(nv)
        delta = 5e-4
        natoms = self.nloc
        nf = self.nf
        generator = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
        cell0 = torch.rand(
            [3, 3], dtype=dtype, device=default_device(), generator=generator
        )
        cell0 = 1.0 * (cell0 + cell0.T) + 5.0 * torch.eye(3, device=default_device())
        cell1 = torch.rand(
            [3, 3], dtype=dtype, device=default_device(), generator=generator
        )
        cell1 = 1.0 * (cell1 + cell1.T) + 5.0 * torch.eye(3, device=default_device())
        cell = torch.stack([cell0, cell1])
        coord = torch.rand(
            [nf, natoms, 3], dtype=dtype, device=default_device(), generator=generator
        )
        coord = torch.matmul(coord, cell)
        cell = cell.view([nf, 9])
        coord = coord.view([nf, natoms * 3])
        atype = (
            torch.stack(
                [
                    torch.IntTensor([0, 0, 1]),
                    torch.IntTensor([1, 0, 1]),
                ]
            )
            .view([nf, natoms])
            .to(default_device())
        )
        nfp, nap = 2, 3
        fparam = torch.rand(
            [nf, nfp], dtype=dtype, device=default_device(), generator=generator
        )
        aparam = torch.rand(
            [nf, natoms, nap], dtype=dtype, device=default_device(), generator=generator
        )
        # Coordinate gradients provide forces, virials and Hessians.
        coord = coord.requires_grad_(True)
        plain = forward_graph(
            model, coord, atype, box=cell, fparam=fparam, aparam=aparam
        )
        result = forward_graph(
            model,
            coord,
            atype,
            box=cell,
            fparam=fparam,
            aparam=aparam,
            compute_hessian=True,
        )
        torch.testing.assert_close(result["energy"], plain["energy"])
        actual = to_numpy_array(result["hessian"])
        width = natoms * 3
        shape = (nf, width, width) if nv == 1 else (nf, nv, width, width)
        assert actual.shape == shape
        reference = np.empty((nf, nv, width, width))
        for i in range(nf):

            def energy(x: np.ndarray, frame: int = i) -> np.ndarray:
                def expand(value: torch.Tensor) -> torch.Tensor:
                    return value[frame].expand(x.shape[0], *value.shape[1:])

                result = forward_graph(
                    model,
                    torch.as_tensor(x, device=atype.device),
                    expand(atype),
                    box=expand(cell),
                    fparam=expand(fparam),
                    aparam=expand(aparam),
                    request=frozenset({"energy"}),
                )
                return to_numpy_array(result["energy"])

            reference[i] = finite_hessian(energy, to_numpy_array(coord[i]), nv, delta)
        np.testing.assert_almost_equal(reference.reshape(shape), actual, decimal=6)

    def test_output_def(self) -> None:
        """Enabling curvature leaves the fitting definition unchanged."""
        model = self._build_model(nv=1)
        fields = model.model_output_def().translated("ener", hessian=True)
        assert fields["hessian"].category == OutputVariableCategory.DERV_R_DERV_R
        assert not model.atomic_output_def()["energy"].r_hessian
        assert "hessian" not in model.translated_output_def()
