# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph execution and export of non-energy outputs."""

import pytest
import torch

from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.pt_expt.execution.graph import (
    GraphInputs,
    forward_graph,
)
from deepmd.pt_expt.execution.samples import (
    sample_geometry,
)
from deepmd.pt_expt.model.batch_graph import (
    build_batch_graph,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train.multi_task import (
    preprocess_shared_params,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..export_helpers import (
    check_graph_export,
)


@pytest.mark.parametrize(
    ("fitting", "keys"),
    [
        ({"type": "dos", "numb_dos": 5}, ("dos", "atom_dos", "dos")),
        ({"type": "dipole"}, ("dipole", "dipole", "global_dipole")),
        ({"type": "polar"}, ("polarizability", "polar", "global_polar")),
        (
            {"type": "property", "task_dim": 3},
            ("property", "atom_property", "property"),
        ),
    ],
)
class TestNonEnergyModel:
    @pytest.mark.usefixtures("deterministic_reductions")
    def test_graph_predictions(self, fitting: dict, keys: tuple[str, str, str]) -> None:
        """Each head retains its neighborhood, derivatives and public axes."""
        key, atom, frame = keys
        if frame == "property":
            fitting = {**fitting, "intensive": True}
        model = get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "dpa1",
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "sel": 2,
                    "neuron": [4, 8],
                    "axis_neuron": 2,
                    "attn_layer": 0,
                    "precision": "float32" if frame == "property" else "float64",
                    "seed": GLOBAL_SEED,
                },
                "fitting_net": {
                    **fitting,
                    "neuron": [8],
                    "precision": "float64",
                    "seed": GLOBAL_SEED,
                },
            }
        ).to(DEVICE)
        generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)
        coord = torch.rand(
            2, 5, 3, dtype=torch.float64, device=DEVICE, generator=generator
        )
        atype = torch.tensor([[0, 1, 0, 1, 0], [1, 0, -1, -1, -1]], device=DEVICE)
        result = model(coord, atype, do_atomic_virial=True)
        # The property head sees all four neighbors in the first frame.
        # The tensor and DOS heads retain the two nearest neighbors.
        reference = BaseModel.deserialize(model.serialize())
        expected = reference.call_common(
            coord.cpu().numpy(),
            atype.cpu().numpy(),
            neighbor_graph_method="dense" if frame == "property" else None,
        )
        tol = 1e-11 if DEVICE.type == "cpu" else 1e-9
        # The property descriptor evaluates its embedding in single precision.
        ref_tol = 32 * torch.finfo(torch.float32).eps if frame == "property" else tol
        for target, source in ((atom, key), (frame, f"{key}_redu")):
            torch.testing.assert_close(
                result[target].cpu(),
                torch.from_numpy(expected[source]),
                rtol=ref_tol,
                atol=ref_tol,
            )
        torch.testing.assert_close(result["mask"], (atype >= 0).int())
        reduced = result[atom].double().sum(dim=1)
        if fitting.get("intensive"):
            reduced = reduced / result["mask"].sum(dim=1, keepdim=True)
        torch.testing.assert_close(result[frame].double(), reduced, rtol=tol, atol=tol)

        fields = {atom, frame, "mask"}
        if frame == "global_dipole":
            fields.update(("force", "virial", "atom_virial"))

            # For isolated frames, the derivative of dipole j with respect to
            # atom i enters its virial with the lever arm x_j - x_i.
            def dipoles(positions: torch.Tensor) -> torch.Tensor:
                out = model(positions, atype, request=frozenset({atom}))
                return out[atom].sum(dim=0)

            jac = torch.autograd.functional.jacobian(dipoles, coord)
            force = -jac.sum(dim=0).permute(1, 2, 0, 3)
            lever = coord[:, None] - coord[:, :, None]
            virial = torch.einsum("jcfia,fijb->ficab", jac, lever).flatten(-2)
            torch.testing.assert_close(result["force"], force, rtol=tol, atol=tol)
            torch.testing.assert_close(
                result["atom_virial"], virial, rtol=tol, atol=tol
            )
            torch.testing.assert_close(
                result["virial"], virial.sum(dim=1), rtol=tol, atol=tol
            )

        assert result.keys() == fields

        # With one atom per frame the two leading lengths coincide.
        single = model(coord[:, :1], atype[:, :1], request=frozenset({atom, frame}))
        assert single.keys() == {atom, frame, "mask"}
        assert single["mask"].shape == (2, 1)
        assert single[atom].shape[:2] == (2, 1)
        torch.testing.assert_close(single[atom][:, 0].double(), single[frame].double())

    def test_graph_export(self, fitting: dict, keys: tuple[str, str, str]) -> None:
        _, atom, frame = keys
        model = (
            get_model(
                {
                    "type_map": ["O", "H"],
                    "descriptor": {
                        "type": "se_e2_a",
                        "rcut": 4.0,
                        "rcut_smth": 0.5,
                        "sel": [8, 6],
                        "seed": GLOBAL_SEED,
                    },
                    "fitting_net": {**fitting, "seed": GLOBAL_SEED},
                }
            )
            .to(DEVICE)
            .eval()
        )
        coord, atype, box = sample_geometry(
            model, nframes=2, nloc=5, dtype=torch.float64, device=DEVICE
        )
        check_graph_export(
            model, coord, atype, box, output_keys=(atom, frame), do_atomic_virial=True
        )


@pytest.mark.parametrize("compact", [True, False], ids=["sum", "conditioned-mean"])
def test_graph_property(compact: bool) -> None:
    """Calibrate and reduce only real nodes on a graph with unequal frame sizes."""
    preset = "dpa4c-mini-v20261111" if compact else "dpa4.5-nano-v20261111"
    head = {
        "type": "property",
        "property_name": "virial",
        "seed": 41,
        "activation_function": "silu",
        "neuron": [16, 16, 32],
        "precision": "float32" if compact else "float64",
        "resnet_dt": not compact,
    }
    if not compact:
        head.update(
            task_dim=3,
            intensive=True,
            distinguish_types=False,
            numb_fparam=1,
            numb_aparam=2,
            dim_case_embd=99,
        )
    config = {
        "preset": preset,
        "type_map": ["O", "H"],
        "descriptor": {"seed": 7, "use_amp": False},
        "fitting_net": head,
    }
    contact = {"bridging_method": "nlh", "bridging_clamp": 0.65, "bridging_support": 2}
    branches, _ = preprocess_shared_params(
        expand_model_preset({"model_dict": {"virial": config}, **contact})
    )
    params = branches["model_dict"]["virial"]
    assert params == expand_model_preset({**config, **contact})
    with pytest.raises(ValueError, match="contact_clamp"):
        get_model({**config, **contact, "descriptor": {"contact_clamp": 0.85}})
    model = get_model(params).to(DEVICE).train()
    descriptor = model.get_descriptor()
    assert descriptor.contact_clamp.inner == 0.65
    assert descriptor.contact_clamp.support == 2
    fitting = model.get_fitting_net()
    assert (fitting.nets[()].layers[1].idt is None) == compact
    rng = torch.Generator(device=DEVICE).manual_seed(51)

    def random(*shape: int) -> torch.Tensor:
        return torch.rand(shape, generator=rng, device=DEVICE, dtype=torch.float64)

    xyz = random(3, 4, 3) * 2
    types = torch.tensor(
        [[0, 1, 0, -1], [-1, -1, -1, -1], [1, -1, -1, -1]],
        device=DEVICE,
        dtype=torch.long,
    )
    opts = {}
    if compact:
        # Beyond the pair cutoff an extensive scalar head equals the learned energy.
        xyz[0, :3] = xyz.new_tensor([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 3.0, 0.0]])
        fitting_config = {k: v for k, v in head.items() if k != "property_name"}
        fitting_config["type"] = "ener"
        energy = get_model({**params, "fitting_net": fitting_config}).to(DEVICE).train()
        learned, pair = energy.atomic_model.fused_decomposition()
        assert pair is not None
        assert model.atomic_model.fused_decomposition()[1] is None
        learned.load_state_dict(model.atomic_model.state_dict())
        expected = energy(xyz, types)
    else:
        fitting.set_case_embd(78)
        fitting.bias_atom_e.copy_(random(2, 3))
        model.atomic_model.out_bias.copy_(random(1, 2, 3))
        model.atomic_model.out_std.copy_(random(1, 2, 3))
        opts = {"fparam": random(3, 1), "aparam": random(3, 4, 2)}

    result = model(xyz, types, **opts)
    atomic = result["atom_virial"]
    reduced = result["virial"]
    assert not atomic[types < 0].count_nonzero()
    assert not reduced[1].count_nonzero()
    (reduced.sum() + atomic.square().mean()).backward()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0 for p in descriptor.parameters()
    )
    if compact:
        torch.testing.assert_close(atomic, expected["atom_energy"])
        torch.testing.assert_close(reduced, expected["energy"])
        # Disabling coordinate derivatives must preserve a property named virial.
        graph, atype, _ = build_batch_graph(model, "dense", xyz, types, None, None)
        inputs = GraphInputs.from_graph(graph, atype, n_local=graph.n_node)
        values = model.forward_common_lower_graph(
            **inputs._asdict(), compute_virial=False
        )
        torch.testing.assert_close(values["virial_redu"], reduced)
    else:
        torch.testing.assert_close(reduced[0], atomic[0, :3].mean(0))
        torch.testing.assert_close(reduced[2], atomic[2, 0])


@pytest.mark.parametrize("kind", ["dipole", "polar"])
def test_tensor_rotation_basis(kind: str) -> None:
    """Only rotation-bearing children contribute rows, even on an empty domain."""
    angular = {
        "type": "se_e3",
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "sel": [2],
        "neuron": [4],
        "seed": GLOBAL_SEED,
    }
    model = {
        "type_map": ["O"],
        "fitting_net": {"type": kind, "neuron": [8], "seed": GLOBAL_SEED},
    }
    with pytest.raises(ValueError, match="requires a rotation matrix"):
        get_model({**model, "descriptor": angular})

    basis = {**angular, "type": "se_e2_a", "axis_neuron": 2}
    descriptor = {"type": "hybrid", "list": [angular, basis]}
    tensor = get_model({**model, "descriptor": descriptor}).to(DEVICE)
    result = forward_graph(
        tensor,
        torch.empty((0, 3), device=DEVICE, dtype=torch.float64),
        torch.empty(0, device=DEVICE, dtype=torch.long),
        n_node=torch.zeros(2, device=DEVICE, dtype=torch.long),
    )
    shape = (3,) if kind == "dipole" else (3, 3)
    assert result[kind].shape == (0, *shape)
    frame = result[f"global_{kind}"]
    torch.testing.assert_close(frame, frame.new_zeros((2, *shape)))
