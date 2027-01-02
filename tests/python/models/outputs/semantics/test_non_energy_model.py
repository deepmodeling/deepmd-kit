# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph execution and export of non-energy outputs."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd import (
    deploy,
    execution,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.binding.samples import (
    sample_geometry,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("fitting", "keys"),
    [
        ({"type": "dos", "numb_dos": 5}, ("atom_dos", "dos")),
        ({"type": "dipole"}, ("dipole", "global_dipole")),
        ({"type": "polar"}, ("polar", "global_polar")),
        (
            {"type": "property", "task_dim": 3},
            ("atom_property", "property"),
        ),
    ],
    ids=["dos", "dipole", "polar", "property"],
)
class TestNonEnergyModel:
    @pytest.mark.usefixtures("deterministic_reductions")
    def test_graph_predictions(self, fitting: dict, keys: tuple[str, str]) -> None:
        """Each head retains its neighborhood, derivatives and public axes."""
        atom, frame = keys
        if frame == "property":
            fitting = {**fitting, "intensive": True}
        model = build(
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
        ).to(default_device())
        generator = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
        coord = torch.rand(
            2, 5, 3, dtype=torch.float64, device=default_device(), generator=generator
        )
        atype = torch.tensor(
            [[0, 1, 0, 1, 0], [1, 0, -1, -1, -1]], device=default_device()
        )
        result = forward_graph(model, coord, atype, do_atomic_virial=True)
        # All pairs are within the cutoff. Supply the four neighbors for the
        # property, or the two nearest for tensor and DOS predictions, directly.
        count = 4 if frame == "property" else 2
        distances = torch.cdist(coord[0], coord[0])
        nearest = distances.argsort(dim=1)[:, 1 : count + 1]
        src = torch.cat((nearest.flatten(), atype.new_tensor([6, 5])))
        dst = torch.cat(
            (
                torch.arange(5, device=default_device()).repeat_interleave(count),
                atype.new_tensor([5, 6]),
            )
        )
        valid = atype >= 0
        xyz = coord[valid]
        graph = NeighborGraph(
            n_node=atype.new_tensor([5, 2]),
            edge_index=torch.stack((src, dst)),
            edge_vec=xyz[src] - xyz[dst],
            edge_mask=torch.ones_like(src, dtype=torch.bool),
            selection=None if count == 4 else NeighborSelection(count, xyz, None),
        )
        inputs = GraphInputs.from_graph(graph, atype[valid], n_local=graph.n_node)
        restored = type(model).deserialize(model.serialize()).to(default_device())
        expected = inputs.evaluate(restored, {}, request=frozenset({atom, frame}))
        tol = 1e-11 if default_device().type == "cpu" else 1e-9
        # The property descriptor evaluates its embedding in single precision.
        ref_tol = 32 * torch.finfo(torch.float32).eps if frame == "property" else tol
        torch.testing.assert_close(
            result[atom][valid], expected[atom], rtol=ref_tol, atol=ref_tol
        )
        torch.testing.assert_close(
            result[frame], expected[frame], rtol=ref_tol, atol=ref_tol
        )
        assert not result[atom][~valid].count_nonzero()
        torch.testing.assert_close(result["mask"], valid.int())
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
                out = forward_graph(model, positions, atype, request=frozenset({atom}))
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
        single = forward_graph(
            model, coord[:, :1], atype[:, :1], request=frozenset({atom, frame})
        )
        assert single.keys() == {atom, frame, "mask"}
        assert single["mask"].shape == (2, 1)
        assert single[atom].shape[:2] == (2, 1)
        torch.testing.assert_close(single[atom][:, 0].double(), single[frame].double())

    def test_graph_export(
        self, fitting: dict, keys: tuple[str, str], tmp_path: Path
    ) -> None:
        atom, frame = keys
        model = (
            build(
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
            .to(default_device())
            .eval()
        )
        coord, atype, box = sample_geometry(
            model, nframes=2, nloc=5, dtype=torch.float64, device=default_device()
        )
        direct = forward_graph(model, coord, atype, box, do_atomic_virial=True)
        expected = {name: direct[name] for name in keys}
        if frame == "global_dipole":
            expected["dipole_force"] = direct["force"].transpose(1, 2)
            expected["dipole_virial"] = direct["virial"].unflatten(-1, (3, 3))
            expected["dipole_atom_virial"] = (
                direct["atom_virial"].transpose(1, 2).unflatten(-1, (3, 3))
            )
        path = tmp_path / f"{frame}.pt2"
        request = execution.Request(outputs=tuple(expected))
        deploy.freeze(
            model, path, entries=((request, execution.Target(default_device())),)
        )
        frames = AtomicFrames(coord, atype, pbc=True, cell=box.reshape(-1, 3, 3))
        with infer.open_session(path) as session:
            actual = session.prepare(outputs=request.outputs)(frames)
        torch.testing.assert_close(actual.valid(atom), direct["mask"].bool())
        torch.testing.assert_close(dict(actual), expected, rtol=1e-10, atol=1e-10)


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
        "descriptor": {"seed": 7},
        "fitting_net": head,
    }
    params = expand_model_preset(config)
    model = build(params).to(default_device()).train()
    descriptor = model.get_descriptor()
    fitting = model.get_fitting_net()
    rng = torch.Generator(device=default_device()).manual_seed(51)

    def random(*shape: int) -> torch.Tensor:
        return torch.rand(
            shape, generator=rng, device=default_device(), dtype=torch.float64
        )

    xyz = random(3, 4, 3) * 2
    types = torch.tensor(
        [[0, 1, 0, -1], [-1, -1, -1, -1], [1, -1, -1, -1]],
        device=default_device(),
        dtype=torch.long,
    )
    opts = {}
    if compact:
        fitting_config = {k: v for k, v in head.items() if k != "property_name"}
        fitting_config["type"] = "ener"
        energy = (
            build({**params, "fitting_net": fitting_config})
            .to(default_device())
            .train()
        )
        energy.atomic_model.load_state_dict(model.atomic_model.state_dict())
        expected = forward_graph(energy, xyz, types)
    else:
        model.eval()
        fitting.set_case_embd(78)
        fitting.bias_atom_e.copy_(random(2, 3))
        opts = {"fparam": random(3, 1), "aparam": random(3, 4, 2)}
        with torch.no_grad():
            unscaled = forward_graph(model, xyz, types, **opts)["atom_virial"]
        bias = random(1, 2, 3)
        scale = random(1, 2, 3)
        model.atomic_model.out_bias.copy_(bias)
        model.atomic_model.out_std.copy_(scale)

    result = forward_graph(model, xyz, types, **opts)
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
        values = evaluate_graph_outputs(model, inputs, compute_virial=False)
        torch.testing.assert_close(values["virial_redu"], reduced)
    else:
        torch.testing.assert_close(
            atomic[types >= 0], unscaled[types >= 0] * scale[0, 0] + bias[0, 0]
        )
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
        build({**model, "descriptor": angular})

    basis = {**angular, "type": "se_e2_a", "axis_neuron": 2}
    descriptor = {"type": "hybrid", "list": [angular, basis]}
    tensor = build({**model, "descriptor": descriptor}).to(default_device())
    result = forward_graph(
        tensor,
        torch.empty((0, 3), device=default_device(), dtype=torch.float64),
        torch.empty(0, device=default_device(), dtype=torch.long),
        n_node=torch.zeros(2, device=default_device(), dtype=torch.long),
    )
    shape = (3,) if kind == "dipole" else (3, 3)
    assert result[kind].shape == (0, *shape)
    frame = result[f"global_{kind}"]
    torch.testing.assert_close(frame, frame.new_zeros((2, *shape)))
