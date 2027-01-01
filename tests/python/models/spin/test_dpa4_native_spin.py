# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 native-spin predictions, spatial symmetries and magnetic derivatives."""

import copy
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import numpy as np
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
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    NativeSpinEnergyModel,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.optimizer.hybrid_muon import (
    parameter_roles,
)
from tests.cases.compositions.native_spin import (
    COMBINED_CHG_SPIN_CONFIG,
    NATIVE_SPIN_CONFIG,
    build_response_model,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
    tetrahedral_spin_configurations,
)
from tests.cases.model_inputs.dpa4 import (
    nio_model_config,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.support.execution.tracing import (
    graph_example,
    trace_graph,
)
from tests.support.numerics.derivatives import (
    _finite_difference,
    check_inversion,
)


def test_spin_backbone_input_projections() -> None:
    """Descriptor-level spin inputs use AdamW even without a magnetic output head."""
    config = nio_model_config()
    config["descriptor"]["use_spin"] = [True, False]
    model = build(config)
    descriptor = model.atomic_model.descriptor
    roles = zip(model.parameters(), parameter_roles(model), strict=True)
    assert {p for p, role in roles if p.ndim == 2 and role == "adamw"} == {
        descriptor.env_seed_embedding.rbf_proj_layer1.w,
        descriptor.env_seed_embedding.spin_output_proj.w,
        descriptor.radial_embedding.net[0].w,
        descriptor.spin_embedding.mag_layer2.w,
        descriptor.spin_embedding.pair_layer.w,
    }


def _spin_frame() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a periodic cluster with nonzero input spin on both species."""
    device = default_device()
    generator = torch.Generator(device=device).manual_seed(GLOBAL_SEED)
    cell = torch.rand((3, 3), dtype=torch.float64, device=device, generator=generator)
    cell = cell + cell.T + 5.0 * torch.eye(3, device=device)
    coord = torch.rand(
        (1, 6, 3), dtype=torch.float64, device=device, generator=generator
    )
    atype = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64, device=device)
    spin = torch.rand(
        coord.shape, dtype=torch.float64, device=device, generator=generator
    )
    return coord @ cell, atype, spin, cell.reshape(1, 9)


def test_graph_magnetic_force_and_hessian() -> None:
    """Magnetic forces are negative spin derivatives on a spin-dependent surface."""
    # Descriptor-level moments condition a plain energy model without a spin wrapper.
    config = nio_model_config()
    config["descriptor"]["use_spin"] = [True, False]
    model = build_response_model(config, 99, default_device())
    coord, atype, spin, box = _spin_frame()
    spin = spin * (atype == 0)[..., None]
    plain = forward_graph(model, coord, atype, box)
    from deepmd.execution.geometry.frames import (
        GraphInputs,
    )
    from deepmd.execution.search.dense import (
        build_neighbor_graph,
    )

    graph = build_neighbor_graph(coord, atype, box, model.get_rcut())
    raw = evaluate_graph_outputs(
        model, GraphInputs(graph, atype.flatten(), spin=spin.reshape(-1, 3))
    )
    out = forward_graph(model, coord, atype, box, spin=spin, method="dense")
    scaled = forward_graph(model, coord, atype, box, spin=2.0 * spin)
    assert (out["energy"] - scaled["energy"]).abs().max() > 1e-6

    # Each pair of frames changes just one component of the same site.
    eps = 1e-4
    shifts = eps * torch.eye(spin.numel(), dtype=spin.dtype, device=spin.device)
    offsets = shifts.reshape(-1, *spin.shape[1:])
    moments = torch.cat((spin + offsets, spin - offsets))
    count = len(moments)
    energy = forward_graph(
        model,
        coord.expand(count, -1, -1),
        atype.expand(count, -1),
        box.expand(count, -1),
        spin=moments,
    )["energy"]
    upper, lower = energy.chunk(2)
    expected = ((lower - upper) / (2 * eps)).reshape_as(spin)
    torch.testing.assert_close(
        raw["energy_derv_r_mag"].reshape_as(spin), expected, rtol=1e-7, atol=1e-6
    )

    # Omitting moments after a magnetic evaluation must clear magnetic outputs.
    repeated = forward_graph(model, coord, atype, box)
    assert "force_mag" not in plain and "force_mag" not in repeated
    # Atomic reductions may reorder additions on CUDA.
    rtol, atol = (0.0, 0.0) if coord.device.type == "cpu" else (1e-10, 1e-12)
    for key in ("energy", "force"):
        torch.testing.assert_close(plain[key], repeated[key], rtol=rtol, atol=atol)

    hessians = [
        forward_graph(
            model,
            coord.clone().requires_grad_(True),
            atype,
            box,
            spin=moment,
            compute_hessian=True,
        )["hessian"]
        for moment in (spin, 2.0 * spin)
    ]
    assert (hessians[0] - hessians[1]).abs().max() > 1e-6


def test_native_spin_predictions_and_reload() -> None:
    """Only magnetic sites respond to the unmasked input moments."""
    from deepmd.execution.kernels.matching.compact import (
        can_export_selected_graph,
    )

    coord, atype, spin, box = _spin_frame()
    model = build_response_model(seed=11, device=default_device())
    out = forward_graph(model, coord, atype, spin=spin, box=box, do_atomic_virial=True)
    assert out["force_mag"].shape == out["force"].shape == (1, 6, 3)
    assert out["atom_virial"].shape == (1, 6, 9)
    torch.testing.assert_close(
        out["mask_mag"], (atype == 0).unsqueeze(-1), rtol=0, atol=0
    )
    assert torch.all(out["force_mag"][atype == 1] == 0)
    assert out["force_mag"][atype == 0].abs().max() > 1e-6

    restored = BaseModel.deserialize(model.serialize()).to(default_device()).eval()
    assert isinstance(restored, NativeSpinEnergyModel)
    assert can_export_selected_graph(restored)
    actual = forward_graph(
        restored, coord, atype, spin=spin, box=box, do_atomic_virial=True
    )
    for key in ("energy", "force", "force_mag", "atom_virial"):
        torch.testing.assert_close(actual[key], out[key], rtol=1e-12, atol=1e-12)


def test_padding_is_not_magnetic_when_last_type_is() -> None:
    """An absent atom never aliases the last magnetic type."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["use_spin"] = [False, True]
    model = build_response_model(config, device=default_device())
    coord, atype, spin, box = _spin_frame()
    atype[:, -1] = -1
    out = forward_graph(model, coord, atype, spin=spin, box=box)
    torch.testing.assert_close(out["mask_mag"], (atype == 1).unsqueeze(-1))
    assert torch.all(out["force_mag"][atype != 1] == 0)
    assert out["force_mag"][atype == 1].abs().max() > 1e-6


def test_traced_magnetic_force_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eager evaluation and the training trace preserve both node layouts."""
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )

    traces = []

    def capture(module: torch.nn.Module, **options: object) -> Mock:
        wrapped = Mock(wraps=module)
        traces.append(wrapped)
        return wrapped

    monkeypatch.setattr(torch, "compile", capture)
    model = build_response_model()
    compiled = ModelExecutor(model)
    coord = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ]
        ],
        dtype=torch.float64,
    ).repeat(2, 1, 1)
    atype = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.int64).repeat(2, 1)
    spin = (torch.arange(18, dtype=torch.float64).reshape(1, 6, 3) / 20.0 + 0.1).repeat(
        2, 1, 1
    )
    box = (8.0 * torch.eye(3, dtype=torch.float64)).reshape(1, 9).repeat(2, 1)
    atype[1, -2:] = -1
    coord[1, -2:] = 0.0
    spin[1, -2:] = 0.0

    real_atom = atype >= 0
    n_node = real_atom.sum(dim=1)
    for training in (False, True):
        model.train(training)
        executor = compiled if training else None
        result = forward_graph(
            model, coord, atype, box=box, spin=spin, executor=executor
        )
        ragged = forward_graph(
            model,
            coord[real_atom],
            atype[real_atom],
            n_node=n_node,
            box=box,
            spin=spin[real_atom],
            executor=executor,
        )
        if training:
            assert len(traces) == 1 and traces[0].call_count == 2
        else:
            assert not traces
        assert result["force"].shape == result["force_mag"].shape == (2, 6, 3)
        assert result["mask_mag"].shape == (2, 6, 1)
        assert torch.all(result["force"][~real_atom] == 0.0)
        assert torch.all(result["force_mag"][~real_atom] == 0.0)
        assert torch.all(~result["mask_mag"][~real_atom])
        torch.testing.assert_close(result["mask"].bool(), real_atom)
        torch.testing.assert_close(ragged["n_node"], n_node)
        for key in ("energy", "virial"):
            torch.testing.assert_close(ragged[key], result[key])
        for key in ("atom_energy", "force", "force_mag", "mask", "mask_mag"):
            torch.testing.assert_close(ragged[key], result[key][real_atom])

    eager = forward_graph(model, coord, atype, spin=spin, box=box)
    for key in (
        "atom_energy",
        "energy",
        "force",
        "force_mag",
        "virial",
        "mask",
        "mask_mag",
    ):
        torch.testing.assert_close(result[key], eager[key])
    weights = tuple(
        parameter
        for name, parameter in model.named_parameters()
        if "spin_embedding" in name
    )

    def gradient(prediction: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        return torch.autograd.grad(prediction["force_mag"].square().sum(), weights)

    reference = gradient(eager)
    assert any(value.count_nonzero() for value in reference)
    torch.testing.assert_close(gradient(result), reference)
    torch.testing.assert_close(gradient(ragged), reference)


def test_charge_and_moments() -> None:
    """Both categorical frame conditions and local moments change the same energy."""
    config = copy.deepcopy(COMBINED_CHG_SPIN_CONFIG)
    config["descriptor"]["default_chg_spin"] = [0.0, 2.0]
    model = build_response_model(config, seed=3)
    assert model.has_chg_spin_ebd() and model.has_spin()
    record = model.serialize()
    tensor = BaseModel.deserialize(record).cpu().eval()
    coord, atype, spin, _ = four_atom_spin_inputs()
    conditions = np.array([[0.0, 0.0], [1.0, 2.0], [0.0, 0.0]])
    coord = np.repeat(coord, 3, axis=0)
    atype = np.repeat(atype, 3, axis=0)
    spin = np.concatenate([spin, spin, 2 * spin])
    args = {
        "coord": torch.from_numpy(coord),
        "atype": torch.from_numpy(atype),
        "spin": torch.from_numpy(spin),
    }
    states = torch.from_numpy(conditions)
    out = forward_graph(model, **args, charge_spin=states)
    reloaded = forward_graph(tensor, **args, charge_spin=states)
    for key in ("energy", "force", "force_mag"):
        torch.testing.assert_close(reloaded[key], out[key], rtol=1e-12, atol=1e-12)
    assert out["force_mag"][0].abs().max() > 1e-6
    # Independent NumPy energies in eV for the same projections and conditions.
    expected = states.new_tensor(
        [[1.718899899554338], [1.9738124805169532], [2.33953793350528]]
    )
    torch.testing.assert_close(out["energy"], expected, rtol=1e-12, atol=1e-12)
    # Both perturbations shift this frame by more than 0.2 eV. A 1 meV floor
    # resolves each response independently of the constant energy offset.
    differences = (out["energy"][1:] - out["energy"][0]).abs()
    assert torch.all(differences > 1e-3)
    single = {name: value[:1] for name, value in args.items()}
    implicit = forward_graph(model, **single)
    explicit = forward_graph(
        model, **single, charge_spin=states.new_tensor([[0.0, 2.0]])
    )
    for key in ("energy", "force", "force_mag"):
        torch.testing.assert_close(implicit[key], explicit[key], rtol=1e-12, atol=1e-12)

    generator = torch.Generator().manual_seed(GLOBAL_SEED)
    sample = graph_example(
        model,
        nframes=2,
        nloc=7,
        capacity=175,
        dtype=torch.float64,
        device=torch.device("cpu"),
        spin=0.1 + torch.rand(14, 3, dtype=torch.float64, generator=generator),
    )
    charge_spin = sample.charge_spin
    charge_spin.copy_(states[:2])
    traced = trace_graph(model, sample)

    def replay() -> dict[str, torch.Tensor]:
        result = traced(*sample.tensor_args())
        ref = evaluate_graph_outputs(model, sample)
        torch.testing.assert_close(
            result["energy"], ref["energy_redu"], rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            result["force_mag"],
            ref["energy_derv_r_mag"].squeeze(-2),
            rtol=1e-12,
            atol=1e-12,
        )
        return result

    result = replay()
    charge_spin[1].copy_(states[0])
    other = replay()
    torch.testing.assert_close(result["energy"][0], other["energy"][0])
    torch.testing.assert_close(result["force_mag"][:7], other["force_mag"][:7])
    assert (result["energy"][1] - other["energy"][1]).abs() > 1e-10


def test_spin_pair_exclusions(tmp_path: Path) -> None:
    """Model exclusions affect the physical graph and are preserved for the host."""
    config = {**NATIVE_SPIN_CONFIG, "pair_exclude_types": [[0, 1]]}
    excluded = build_response_model(config, 11, default_device())
    assert [list(pair) for pair in excluded.atomic_model.pair_exclude_types] == [[0, 1]]
    record = excluded.serialize()
    record["pair_exclude_types"] = []
    baseline = BaseModel.deserialize(record).to(default_device()).eval()
    coord, atype, spin, box = _spin_frame()
    frames = AtomicFrames(
        coord, atype, pbc=True, cell=box.reshape(1, 3, 3), conditions={"spin": spin}
    )
    request = execution.Request(outputs=("energy",))
    energies = []
    for name, model in (("excluded", excluded), ("all", baseline)):
        assert not model.atomic_model.descriptor.exclude_types
        reference = forward_graph(model, coord, atype, spin=spin, box=box)["energy"]
        path = tmp_path / f"{name}.pt2"
        artifact = deploy.freeze(
            model, path, entries=((request, execution.Target(default_device())),)
        )
        assert artifact.info.spin_scheme == "native"
        assert artifact.info.virtual_scale is None
        with infer.open_session(path) as session:
            result = session.prepare(outputs=request.outputs)(frames)
        torch.testing.assert_close(
            result["energy"], reference.squeeze(-1), rtol=1e-10, atol=1e-10
        )
        energies.append(result["energy"])
    assert (energies[0] - energies[1]).abs().max() > 1e-6


@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_native_spin_resolves_zero_total_neighbor_correlations(
    spin_mode: str,
) -> None:
    """Equal first spin moments retain distinct second-order correlations."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["scheme"] = f"native:{spin_mode}"
    model = build(config)
    model = model.to(device="cpu", dtype=torch.float64).eval()
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                0.1
                * torch.randn(
                    parameter.shape, generator=generator, dtype=parameter.dtype
                )
            )
    coord, atype, spin_a, spin_b = (
        torch.from_numpy(value) for value in tetrahedral_spin_configurations()
    )
    first = forward_graph(model, coord, atype, spin=spin_a)
    second = forward_graph(model, coord, atype, spin=spin_b)
    zero = forward_graph(model, coord, atype, spin=torch.zeros_like(spin_a))
    assert (first["energy"] - zero["energy"]).abs().max() > 1e-8
    assert (first["energy"] - second["energy"]).abs().max() > 1e-8


def test_native_spin_requires_environment_seed() -> None:
    """The native model retains its neighbor spin-correlation path."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["descriptor"]["use_env_seed"] = False
    with pytest.raises(ValueError, match=r"Native spin requires.*use_env_seed=True"):
        build(config)


@pytest.mark.parametrize(
    ("spin_mode", "options"),
    [
        pytest.param("exchange", {}, id="exchange"),
        pytest.param("orbit", {}, id="orbit"),
        pytest.param("orbit", {"edge_cartesian": True}, id="edge"),
        pytest.param("orbit", {"node_cartesian": "default:1"}, id="node"),
        pytest.param("exchange", {"node_wise_so3": True}, id="node_so3"),
        pytest.param("orbit", {"message_node_so3": True}, id="message_so3"),
        pytest.param("orbit", {"ffn_so3_grid": True}, id="ffn_so3"),
        pytest.param(
            "exchange",
            {"n_blocks": 1, "so3_readout": "glu", "readout_layers": 2},
            id="readout_glu",
        ),
        pytest.param(
            "orbit",
            {"n_blocks": 1, "so3_readout": "mlp", "readout_layers": 2},
            id="readout_mlp",
        ),
    ],
)
def test_native_spin_physical_symmetries(spin_mode: str, options: dict) -> None:
    """Energy and its gradients obey time reversal and axial O(3) transformations."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    config["spin"]["scheme"] = f"native:{spin_mode}"
    config["descriptor"].update(edge_cartesian=False, node_cartesian="none")
    config["descriptor"].update(options)
    model = build_response_model(config, seed=517).double()
    coord, atype, spin, _ = (
        torch.from_numpy(value) for value in four_atom_spin_inputs()
    )
    check_strain = spin_mode == "orbit" and not options
    original = forward_graph(
        model, coord, atype, spin=spin, do_atomic_virial=check_strain
    )
    flipped = forward_graph(model, coord, atype, spin=-spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(flipped[key], original[key], atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        flipped["force_mag"], -original["force_mag"], atol=0.0, rtol=0.0
    )
    zero = forward_graph(model, coord, atype, spin=torch.zeros_like(spin))
    torch.testing.assert_close(
        zero["force_mag"], torch.zeros_like(spin), atol=0.0, rtol=0.0
    )
    assert original["force_mag"].abs().max() > 1e-8
    assert (original["energy"] - zero["energy"]).abs().max() > 1e-8
    torch.testing.assert_close(
        original["force_mag"][:, 2],
        torch.zeros_like(spin[:, 2]),
        atol=0.0,
        rtol=0.0,
    )

    generator = torch.Generator().manual_seed(19)
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, generator=generator, dtype=torch.float64)
    )
    rotation = rotation * torch.linalg.det(rotation)
    for transform in (rotation, -rotation, -torch.eye(3, dtype=torch.float64)):
        axial = torch.linalg.det(transform) * transform
        transformed = forward_graph(
            model, coord @ transform.T, atype, spin=spin @ axial.T
        )
        torch.testing.assert_close(
            transformed["energy"], original["energy"], atol=2e-10, rtol=2e-10
        )
        torch.testing.assert_close(
            transformed["force"],
            original["force"] @ transform.T,
            atol=2e-9,
            rtol=2e-9,
        )
        torch.testing.assert_close(
            transformed["force_mag"],
            original["force_mag"] @ axial.T,
            atol=2e-9,
            rtol=2e-9,
        )
    rotated = forward_graph(model, coord, atype, spin=spin @ rotation.T)
    if spin_mode == "exchange":
        torch.testing.assert_close(
            rotated["energy"], original["energy"], atol=2e-12, rtol=2e-12
        )
        torch.testing.assert_close(
            rotated["force_mag"],
            original["force_mag"] @ rotation.T,
            atol=2e-11,
            rtol=2e-11,
        )
    else:
        assert (rotated["energy"] - original["energy"]).abs().max() > 1e-8
    if check_strain:
        # A fixed spin direction breaks the symmetry between shear components.
        def energy(transform: np.ndarray) -> np.ndarray:
            values = forward_graph(
                model,
                coord @ torch.from_numpy(transform).mT,
                atype.expand(len(transform), -1),
                spin=spin.expand(len(transform), -1, -1),
                request=frozenset({"energy"}),
            )
            return values["energy"].detach().numpy()

        virial = -_finite_difference(energy, np.eye(3)[None], 5e-6)
        assert np.max(np.abs(virial - virial.swapaxes(-1, -2))) > 1e-4
        np.testing.assert_allclose(
            original["virial"].detach().numpy(), virial.reshape(1, 9), rtol=0, atol=1e-7
        )
        torch.testing.assert_close(original["atom_virial"].sum(1), original["virial"])


@pytest.mark.parametrize("native", [False, True])
def test_o3_energy_force_with_bridging(native: bool) -> None:
    """Analytical bridging preserves inversion symmetry and total torque."""
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    if not native:
        config.pop("spin")
    config["bridging_method"] = "zbl"
    config["descriptor"].update(
        parity=True,
        channels=8,
        l_schedule=[1, 2],
        ffn_so3_grid=True,
        so3_readout="mlp",
    )
    model = build(config).to(device="cpu", dtype=torch.float64).eval()
    perturb_parameters(model, seed=541)
    coord, atype, spin, _ = (
        torch.from_numpy(value) for value in four_atom_spin_inputs()
    )
    args = {"atype": atype, "spin": spin if native else None}
    original = forward_graph(model, coord, **args)
    inverted = forward_graph(model, -coord, **args)
    check_inversion(original, inverted)
    if native:
        # Spin-orbit coupling exchanges torque between positions and spins.
        orbital = torch.linalg.cross(coord, original["force"]).sum(dim=1)
        magnetic = torch.linalg.cross(spin, original["force_mag"]).sum(dim=1)
        assert magnetic.abs().max() > 1e-8
        torch.testing.assert_close(orbital, -magnetic, atol=2e-8, rtol=0)
        assert original["force_mag"].abs().max() > 1e-8
        torch.testing.assert_close(
            inverted["force_mag"], original["force_mag"], atol=2e-9, rtol=2e-9
        )
        reversed_spin = forward_graph(model, coord, atype, spin=-spin)
        torch.testing.assert_close(
            reversed_spin["energy"], original["energy"], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            reversed_spin["force_mag"], -original["force_mag"], atol=0.0, rtol=0.0
        )
