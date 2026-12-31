# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bias adjustment, trainable charges and shared curvature objectives."""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.train.prepare.bias import (
    change_model_out_bias,
)

from ...cases.models.long_range import (
    NEUTRAL,
    _config,
)
from ..support.long_range import (
    _batch,
    _model,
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
    change_model_out_bias(model, lambda: sample, "change-by-statistic")
    torch.testing.assert_close(
        model.atomic_model.out_bias, bias_before, atol=1e-10, rtol=0
    )
    after = model(coord, atype)["energy"].detach().cpu().numpy()
    np.testing.assert_allclose(after, energy, atol=1e-10)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_parameter_gradients_and_freezing(kernel: str) -> None:
    """Each loss reaches all active parameters of the charge model and kernel."""
    coord, atype = _batch()
    for constraint in (None, NEUTRAL):
        model = _model(kernel, constraint=constraint).train()
        out = model(coord, atype)
        long_range = model.atomic_model.long_range
        bias = long_range.charge_net.nets[0].layers[-1].b
        params = dict(long_range.named_parameters())
        for key in ("energy", "force"):
            gradients = torch.autograd.grad(
                out[key].square().sum(),
                tuple(params.values()),
                retain_graph=key == "energy",
            )
            for (name, parameter), gradient in zip(
                params.items(), gradients, strict=True
            ):
                assert torch.isfinite(gradient).all(), (key, name)
                if constraint is not None and parameter is bias:
                    # The neutral projection removes a common bias on channel zero.
                    gradient = gradient[..., 1:]
                if gradient.numel():
                    assert gradient.abs().max() > 0, (key, name)

    for frozen, active in (("kernel", "charge_net"), ("charge_net", "kernel")):
        config = _config(kernel)
        config["long_range"][frozen]["trainable"] = False
        model = get_model(config).to(env.DEVICE).train()
        model(coord, atype)["energy"].sum().backward()
        interaction = model.atomic_model.long_range
        assert not any(
            p.requires_grad for p in getattr(interaction, frozen).parameters()
        )
        assert any(
            p.grad is not None and p.grad.abs().max() > 0
            for p in getattr(interaction, active).parameters()
        )


def _reference_les_hvp(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    probes: torch.Tensor,
) -> torch.Tensor:
    """Project the Cartesian Hessian of a single neutral frame."""
    from deepmd.execution.neighbor.graph_builder import (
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


def test_shared_les_curvature() -> None:
    """Switching objectives preserves the complete potential and its pullbacks."""
    from deepmd.config.multi_task import (
        preprocess_shared_params,
    )
    from deepmd.train.loss import (
        EnergyLoss,
        PropertyLoss,
    )
    from deepmd.train.objective import (
        TrainingObjective,
    )
    from deepmd.train.tasks import (
        TrainingTask,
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
    tasks = {
        key: TrainingTask(key, model, objectives[key]) for key, model in models.items()
    }
    wrapper = TrainingObjective(tasks).train()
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
