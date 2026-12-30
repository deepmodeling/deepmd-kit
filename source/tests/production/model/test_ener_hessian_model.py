# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy Hessians and projected derivatives.

Verifies that the autograd-based hessian (second derivative of energy
w.r.t. coordinates) produced by ``EnergyModel.enable_hessian()`` matches
a central finite-difference reference.

Tested via ``forward()``, the user-facing call interface.

Parametrized over ``nv`` (number of energy components) to cover both
single-component (nv=1) and multi-component (nv=2) outputs.
"""

import typing
import unittest

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor import DescrptSeA as DPDescrptSeA
from deepmd.dpmodel.fitting import InvarFitting as DPInvarFitting
from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.model import (
    EnergyModel,
)

from ...seed import (
    GLOBAL_SEED,
)

dtype = torch.float64


def to_numpy_array(xx):
    if isinstance(xx, torch.Tensor):
        return xx.detach().cpu().numpy()
    return np.asarray(xx)


def finite_hessian(f, x, delta=1e-6):
    """Compute hessian by central finite difference.

    Uses the 4-point stencil:
    (f(+d,+d) + f(-d,-d) - f(+d,-d) - f(-d,+d)) / (4*d^2).
    """
    in_shape = x.shape
    assert len(in_shape) == 1
    y0 = f(x)
    out_shape = y0.shape
    res = np.empty(out_shape + in_shape + in_shape)
    for iidx in np.ndindex(*in_shape):
        for jidx in np.ndindex(*in_shape):
            i0 = np.zeros(in_shape)
            i1 = np.zeros(in_shape)
            i2 = np.zeros(in_shape)
            i3 = np.zeros(in_shape)
            i0[iidx] += delta
            i2[iidx] += delta
            i1[iidx] -= delta
            i3[iidx] -= delta
            i0[jidx] += delta
            i1[jidx] += delta
            i2[jidx] -= delta
            i3[jidx] -= delta
            y0 = f(x + i0)
            y1 = f(x + i1)
            y2 = f(x + i2)
            y3 = f(x + i3)
            res[(Ellipsis, *iidx, *jidx)] = (y0 + y3 - y1 - y2) / (4 * delta**2.0)
    return res


class TestHessianModel:
    """Test ``EnergyModel.enable_hessian()`` against finite-difference hessian.

    Checks:
    1. Energy from the hessian-enabled model matches the plain model.
    2. The analytical hessian agrees with the finite-difference hessian
       to 6 decimal places.
    3. The output definitions correctly reflect ``r_hessian=True`` and
       contain the ``DERV_R_DERV_R`` category.
    """

    nf = 2
    nloc = 3
    rcut = 4.0
    rcut_smth = 3.0
    sel: typing.ClassVar[list[int]] = [10, 10]
    nt = 2

    def _build_models(self, nv: int) -> None:
        """Build hessian-enabled and plain models with the given nv."""
        torch.manual_seed(2)
        type_map = ["foo", "bar"]
        ds_dp = DPDescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
            neuron=[2, 4, 8],
            axis_neuron=2,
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
        )
        md_dp = DPEnergyModel(ds_dp, ft_dp, type_map=type_map)
        serialized = md_dp.serialize()
        self.model_hess = EnergyModel.deserialize(serialized).to(env.DEVICE)
        self.model_hess.enable_hessian()
        self.model_valu = EnergyModel.deserialize(serialized).to(env.DEVICE)

    @pytest.mark.parametrize("nv", [1, 2])  # number of energy components
    def test_hessian(self, nv) -> None:
        """Analytical hessian from forward() must match finite-difference hessian."""
        self._build_models(nv)
        places = 6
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
        # energy from hessian model must match the plain model
        torch.testing.assert_close(ret_dict0["energy"], ret_dict1["energy"])
        ana_hess = ret_dict0["hessian"]

        # compute finite-difference hessian as reference
        fnt_hess = []
        for ii in range(nf):

            def np_infer(
                xx,
                ii=ii,
            ):
                xx_t = (
                    torch.as_tensor(xx, device=atype.device)
                    .unsqueeze(0)
                    .requires_grad_(True)
                )
                ret = self.model_valu.forward(
                    xx_t,
                    atype[ii].unsqueeze(0),
                    box=cell[ii].unsqueeze(0),
                    fparam=fparam[ii].unsqueeze(0),
                    aparam=aparam[ii].unsqueeze(0),
                )
                ret = {kk: to_numpy_array(ret[kk]) for kk in ret}
                return ret

            def ff(xx):
                return np_infer(xx)["energy"]

            xx = to_numpy_array(coord[ii])
            fnt_hess.append(finite_hessian(ff, xx, delta=delta))

        ana_hess_np = to_numpy_array(ana_hess)
        fnt_hess = np.stack(fnt_hess).reshape(ana_hess_np.shape)
        np.testing.assert_almost_equal(fnt_hess, ana_hess_np, decimal=places)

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


@pytest.mark.parametrize(
    "preset",
    [
        "dpa4.5-nano-v20261111",
        "dpa4c-mini-v20261111",
    ],
)
def test_projected_hessian_training(preset: str) -> None:
    """Joint supervision preserves the center and the projected Hessian gradients."""
    from deepmd.config.presets import (
        expand_model_preset,
    )
    from deepmd.dpmodel.loss import (
        EnergyLoss,
    )
    from deepmd.execution.neighbor.graph_builder import (
        build_neighbor_graph_for_method,
    )
    from deepmd.model import (
        get_model,
    )
    from deepmd.train.data import (
        TrainingTask,
    )
    from deepmd.train.graph import (
        forward_hessian_objective,
    )
    from deepmd.train.wrapper import (
        ModelWrapper,
    )

    params = expand_model_preset(
        {
            "preset": preset,
            "type_map": ["O", "H"],
            "preset_out_bias": {"energy": [-4.25, 0.0]},
            "descriptor": {"precision": "float64", "seed": 42},
            "fitting_net": {"precision": "float64", "seed": 43},
        }
    )
    if params["descriptor"]["type"] == "dpa4":
        params["descriptor"]["sel"] = [32, 32]
    model = get_model(params).cpu().eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.82, 0.06, -0.11], [0.2, 1.0, 0.35]]], dtype=dtype
    )
    atype = torch.tensor([[0, 1, 1]])
    probes = (
        torch.randint(
            2, (1, 3, 3, 2), generator=torch.Generator().manual_seed(GLOBAL_SEED)
        ).to(dtype)
        * 2
        - 1
    )

    def energy(positions: torch.Tensor) -> torch.Tensor:
        # A coordinate-space reference differentiates the entire energy,
        # including topology construction, independently of force assembly.
        atomic = model.atomic_model
        graph = build_neighbor_graph_for_method(
            "dense", positions, atype, None, model.get_rcut(), atomic.pair_excl
        )
        topologies = atomic.build_topologies(
            positions.reshape(-1, 3),
            graph.n_node,
            None,
            atype=atype.reshape(-1),
            pair_excl=atomic.pair_excl,
        )
        return atomic.forward_common_atomic_graph(
            graph, atype.reshape(-1), topologies=topologies
        )["energy"].sum()

    hessian = torch.autograd.functional.hessian(
        energy, coord, create_graph=True
    ).reshape(1, 9, 9)
    target = (hessian @ probes.reshape(1, 9, 2)).reshape_as(probes)
    weights = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(value: torch.Tensor, *, retain: bool = False) -> torch.Tensor:
        grads = torch.autograd.grad(
            value.square().sum(), weights, allow_unused=True, retain_graph=retain
        )
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).flatten()
                for p, g in zip(weights, grads, strict=True)
            ]
        )

    full_gradient = gradients(hessian, retain=True)
    projected_gradient = gradients(target)
    labels = {
        "energy": torch.zeros(1, 1, dtype=dtype),
        "force": torch.zeros_like(coord),
        "virial": torch.zeros(1, 9, dtype=dtype),
        "find_energy": 1.0,
        "find_force": 1.0,
        "find_virial": 1.0,
    }
    for options, expected, expected_gradient, tol in (
        (None, hessian, full_gradient, 1e-10),
        ({"num_probes": 2}, target, projected_gradient, 1e-10),
        (
            {"num_probes": 2, "method": "finite_difference", "displacement": 1e-5},
            target,
            projected_gradient,
            1e-6,
        ),
    ):
        if options is None:
            key, metric = "hessian", "rmse_h"
            data = {"hessian": torch.zeros_like(hessian), "find_hessian": 1.0}
        else:
            key, metric = "hvp", "rmse_hvp"
            data = {"hvp_probe": probes, "hvp": torch.zeros_like(probes)}
        objective = EnergyLoss(
            starter_learning_rate=1.0,
            start_pref_h=1.0,
            limit_pref_h=1.0,
            start_pref_v=1.0,
            limit_pref_v=1.0,
            hvp=options,
        )
        task = TrainingTask("Default", model, objective)
        wrapper = ModelWrapper({task.key: task}).train()
        batch_labels = labels | data
        loss, metrics, _ = wrapper(coord, atype, label=batch_labels, cur_lr=1.0)
        assert loss.isfinite() and metrics[metric] > 0
        assert {"rmse_e", "rmse_f", "rmse_v"} <= metrics.keys()
        nprobes = 1 if options is None else probes.shape[-1]
        torch.testing.assert_close(
            metrics[metric],
            expected.norm() / (coord.numel() * nprobes**0.5),
            atol=0.0,
            rtol=tol,
        )
        inputs = {
            "coord": coord,
            "atype": atype,
            "n_node": None,
            "do_atomic_virial": False,
        }
        with wrapper.matmul_precision.projected(objective.hessian_method):
            output = forward_hessian_objective(
                model,
                inputs,
                batch_labels,
                objective.hvp,
                request=objective.required_outputs,
            )
            if objective.hessian_method == "finite_difference":
                center = model(coord, atype)
                for field in ("energy", "force", "virial"):
                    torch.testing.assert_close(
                        output[field], center[field], rtol=1e-10, atol=1e-12
                    )
        for actual, reference in (
            (output[key], expected),
            (gradients(output[key]), expected_gradient),
        ):
            assert actual.shape == reference.shape
            assert (actual - reference).norm() <= tol * reference.norm()


if __name__ == "__main__":
    unittest.main()
