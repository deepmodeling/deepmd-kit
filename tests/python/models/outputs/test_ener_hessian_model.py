# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check scalar and multicomponent energy Hessians against central differences."""

import typing
from collections.abc import (
    Callable,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.descriptor import DescrptSeA as DPDescrptSeA
from deepmd.dpmodel.fitting import InvarFitting as DPInvarFitting
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.dpa3 import (
    deployment_config,
)
from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.seed import (
    GLOBAL_SEED,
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
    model = get_model(config).to(env.DEVICE)
    model.enable_hessian()
    coord = torch.zeros(2, 2, 3, dtype=dtype, device=env.DEVICE)
    coord[:, 1, 0] = torch.arange(1, 3, device=env.DEVICE)
    atype = torch.tensor([[0, 1], [0, 1]], device=env.DEVICE)
    result = model(coord, atype, do_atomic_virial=True)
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

    def _build_models(self, nv: int) -> None:
        """Build hessian-enabled and plain models with the given nv."""
        type_map = ["foo", "bar"]
        ds_dp = DPDescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
            neuron=[2, 4, 8],
            axis_neuron=2,
            seed=2,
        )
        ft_dp = DPInvarFitting(
            "energy",
            self.nt,
            ds_dp.get_dim_out(),
            nv,
            mixed_types=ds_dp.mixed_types(),
            numb_fparam=2,
            numb_aparam=3,
            neuron=[4, 4, 4],
            seed=3,
        )
        md_dp = DPEnergyModel(ds_dp, ft_dp, type_map=type_map)
        serialized = md_dp.serialize()
        self.model_hess = EnergyModel.deserialize(serialized).to(env.DEVICE)
        self.model_hess.enable_hessian()
        self.model_valu = EnergyModel.deserialize(serialized).to(env.DEVICE)

    @pytest.mark.parametrize("nv", [1, 2])  # number of energy components
    def test_hessian(self, nv: int) -> None:
        """Analytical hessian from forward() must match finite-difference hessian."""
        self._build_models(nv)
        delta = 5e-4
        natoms = self.nloc
        nf = self.nf
        generator = torch.Generator(device=env.DEVICE).manual_seed(GLOBAL_SEED)
        cell0 = torch.rand([3, 3], dtype=dtype, device=env.DEVICE, generator=generator)
        cell0 = 1.0 * (cell0 + cell0.T) + 5.0 * torch.eye(3, device=env.DEVICE)
        cell1 = torch.rand([3, 3], dtype=dtype, device=env.DEVICE, generator=generator)
        cell1 = 1.0 * (cell1 + cell1.T) + 5.0 * torch.eye(3, device=env.DEVICE)
        cell = torch.stack([cell0, cell1])
        coord = torch.rand(
            [nf, natoms, 3], dtype=dtype, device=env.DEVICE, generator=generator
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
            .to(env.DEVICE)
        )
        nfp, nap = 2, 3
        fparam = torch.rand(
            [nf, nfp], dtype=dtype, device=env.DEVICE, generator=generator
        )
        aparam = torch.rand(
            [nf, natoms, nap], dtype=dtype, device=env.DEVICE, generator=generator
        )
        # Coordinate gradients provide forces, virials and Hessians.
        coord = coord.requires_grad_(True)
        ret_dict0 = self.model_hess.forward(
            coord, atype, box=cell, fparam=fparam, aparam=aparam
        )
        ret_dict1 = self.model_valu.forward(
            coord, atype, box=cell, fparam=fparam, aparam=aparam
        )
        torch.testing.assert_close(ret_dict0["energy"], ret_dict1["energy"])
        actual = to_numpy_array(ret_dict0["hessian"])
        width = natoms * 3
        shape = (nf, width, width) if nv == 1 else (nf, nv, width, width)
        assert actual.shape == shape
        reference = np.empty((nf, nv, width, width))
        for i in range(nf):

            def energy(x: np.ndarray, frame: int = i) -> np.ndarray:
                def expand(value: torch.Tensor) -> torch.Tensor:
                    return value[frame].expand(x.shape[0], *value.shape[1:])

                result = self.model_valu(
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
        """Output defs: r_hessian flag and DERV_R_DERV_R category."""
        self._build_models(nv=1)
        assert self.model_hess.atomic_output_def()["energy"].r_hessian
        assert not self.model_valu.atomic_output_def()["energy"].r_hessian
        assert self.model_hess.model_output_def()["energy"].r_hessian
        assert (
            self.model_hess.model_output_def()["energy_derv_r_derv_r"].category
            == OutputVariableCategory.DERV_R_DERV_R
        )
