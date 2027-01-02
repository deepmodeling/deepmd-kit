# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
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
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    SpinModel,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_indices,
)
from deepmd.execution.binding.executor import (
    ModelExecutor,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.geometry.spin import (
    build_spin_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.inheritance import (
    apply_checkpoint_defaults,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_DATA,
    SPIN_DPA3_DATA,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)

dtype = torch.float64


def _make_model() -> SpinModel:
    return build(SPIN_DATA).to(default_device()).eval()


def _periodic_frame() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(GLOBAL_SEED)
    cell = torch.rand((3, 3), dtype=dtype, generator=generator)
    cell = cell + cell.T + 5.0 * torch.eye(3, dtype=dtype)
    coord = torch.rand((1, 6, 3), dtype=dtype, generator=generator) @ cell
    spin = 0.5 * torch.rand(coord.shape, dtype=dtype, generator=generator)
    atype = torch.tensor([[0, 0, 1, 0, 1, 1]], device=default_device())
    return (
        coord.to(default_device()),
        atype,
        spin.to(default_device()),
        cell[None].to(default_device()),
    )


def _padded_frames(
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(GLOBAL_SEED)
    coord = scale * torch.rand((2, 6, 3), dtype=dtype, generator=generator)
    spin = torch.rand(coord.shape, dtype=dtype, generator=generator)
    atype = torch.tensor(
        [[0, 0, 1, 0, 1, 1], [0, 0, 1, 0, -1, -1]], device=default_device()
    )
    coord[1, -2:] = 0.0
    spin[1, -2:] = 0.0
    box = (8.0 * torch.eye(3, dtype=dtype, device=default_device())).repeat(2, 1, 1)
    return coord.to(default_device()), atype, spin.to(default_device()), box


@pytest.fixture
def eager_backend(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record calls to the captured program without backend compilation."""
    trace = Mock()

    def capture(module: torch.nn.Module, **options: object) -> Mock:
        trace.side_effect = module
        return trace

    monkeypatch.setattr(torch, "compile", capture)
    return trace


def test_output_shapes_and_reload() -> None:
    model = _make_model()
    backbone = model.backbone_model
    assert backbone.get_dp_atomic_model() is backbone.atomic_model
    assert model.get_dp_atomic_model() is backbone.atomic_model
    coord, atype, spin, box = _periodic_frame()
    result = forward_graph(model, coord, atype, spin=spin, box=box)
    assert result["energy"].shape == (1, 1)
    assert result["atom_energy"].shape == (1, 6, 1)
    assert result["force"].shape == result["force_mag"].shape == (1, 6, 3)
    assert result["mask_mag"].shape == (1, 6, 1)
    assert result["virial"].shape == (1, 9)
    restored = BaseModel.deserialize(model.serialize()).to(default_device()).eval()
    assert isinstance(restored, SpinModel)
    torch.testing.assert_close(
        forward_graph(restored, coord, atype, spin=spin, box=box),
        result,
        rtol=1e-10,
        atol=1e-10,
    )


def test_mixed_size_padding_mask_is_public() -> None:
    """Padded atoms have false masks and zero energy and forces."""
    coord, atype, spin, box = _padded_frames(scale=8.0)
    spin[:, 0] = 0.0
    reference = forward_graph(_make_model(), coord, atype, spin=spin, box=box)
    spin[atype < 0] = torch.nan
    model = build(normalize_model(SPIN_DATA)).to(default_device()).eval()
    with pytest.raises(ValueError, match="spin"):
        forward_graph(model, coord, atype, spin=spin.transpose(0, 1), box=box)
    result = forward_graph(model, coord, atype, spin=spin, box=box)
    torch.testing.assert_close(result, reference, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(result["mask"].bool(), atype >= 0)
    for key in ("mask_mag", "atom_energy", "force", "force_mag"):
        assert not result[key][atype < 0].count_nonzero()


def test_flat_site_layout() -> None:
    """Local, ghost and padding blocks keep separate pairs in a flat batch."""
    rows = torch.arange(7)
    index = site_indices(torch.tensor([3, 0, 2]), torch.tensor([1, 0, 2]), 7)
    packed = index.pack(rows, rows + 7)
    torch.testing.assert_close(
        packed, torch.tensor([0, 7, 1, 2, 8, 9, 3, 4, 10, 11, 5, 6, 12, 13])
    )
    torch.testing.assert_close(packed[index.real], rows)
    torch.testing.assert_close(packed[index.virtual], rows + 7)


def test_virtual_site_geometry_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    """FP64 binding keeps physical and virtual endpoints distinct at 2**24 Å."""
    config = copy.deepcopy(SPIN_DATA)
    config["spin"]["virtual_scale"] = [0.25]
    model = build(config).cpu().eval()
    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    coord = torch.tensor([[[2**24, 0, 0], [2**24 + 1, 0, 0]]], dtype=dtype)
    spin = coord.new_tensor([[[1, 0, 0], [-1, 0, 0]]])
    types = torch.zeros((1, 2), dtype=torch.int64)
    frames = AtomicFrames(coord, types, conditions={"spin": spin})
    request = execution.Request(("energy",))
    target = execution.Target(coord.device, geometry_dtype=dtype)
    sites = torch.cat((coord[0], coord[0] + 0.25 * spin[0]))
    owners = coord[0].repeat(2, 1)
    batches = []
    for method in (None, "dense"):
        evaluate = execution.bind(model, request, target, graph_method=method)
        evaluate(frames, geometries=batches)
        batches.append(evaluate.prepare_graph(frames).batch)
    batches.append(
        build_spin_graph(
            model,
            coord[0],
            types[0],
            spin[0],
            torch.tensor([2]),
            None,
            torch.tensor([[1, 0], [0, 1]]),
            torch.ones(2, dtype=torch.bool),
        )
    )
    for batch in batches:
        graph = batch.graph
        src, dst = graph.edge_index
        assert src.numel() == 12
        torch.testing.assert_close(graph.selection.centers, sites, rtol=0, atol=0)
        torch.testing.assert_close(
            graph.edge_vec, sites[src] - sites[dst], rtol=0, atol=0
        )
        torch.testing.assert_close(
            graph.selection.displacements, owners[src] - owners[dst], rtol=0, atol=0
        )


def test_signed_spin_image_derivatives() -> None:
    """Both sites of an image contribute to its owner's force and virial."""
    config = copy.deepcopy(SPIN_DATA)
    config["spin"]["virtual_scale"] = [-0.314]
    model = build(config).cpu()
    coord = torch.tensor([[[1.0, 2.0, 3.0], [7.0, 2.0, 3.0]]], dtype=dtype)
    atype = torch.tensor([[0, 1]])
    spin = coord.new_tensor([[[1.0, 0.5, -0.3], [0.0, 0.0, 0.0]]]).requires_grad_()
    cell = 8.0 * torch.eye(3, dtype=dtype)[None]
    reference = forward_graph(
        model, coord, atype, spin=spin, box=cell, do_atomic_virial=True
    )
    grad = torch.autograd.grad(reference["energy"].sum(), spin)[0]
    assert grad.abs().max().item() > 0.0
    torch.testing.assert_close(reference["force_mag"], -grad)
    torch.testing.assert_close(reference["mask_mag"], (atype == 0)[..., None])

    # Only the nearest periodic image of the other atom is in range.
    owners = torch.tensor([0, 1, 1, 0])
    images = coord[0, owners]
    images[2:, 0] += coord.new_tensor([-8.0, 8.0])
    moments = spin.detach()[0, owners]
    batch = build_spin_graph(
        model,
        images,
        atype[0, owners].short(),
        moments,
        torch.tensor([4]),
        torch.tensor([2]),
        torch.tensor([[2, 3], [0, 1]]),
        torch.ones(2, dtype=torch.bool),
    )
    inputs = GraphInputs.from_graph(
        batch.graph, batch.atype, n_local=batch.graph.n_local, spin=moments
    )
    for atomic in (False, True):
        result = inputs.evaluate(
            model, {}, do_atomic_virial=atomic, input_precision=images.dtype
        )
        torch.testing.assert_close(result["virial"], reference["virial"])
        torch.testing.assert_close(result["mask_mag"][:2], reference["mask_mag"][0])
        fields = ("force", "force_mag")
        if atomic:
            fields += ("atom_virial",)
        for key in fields:
            expected = reference[key][0]
            folded = torch.zeros_like(expected).index_add(0, owners, result[key])
            torch.testing.assert_close(folded, expected)


@pytest.mark.parametrize("slots", [1, 2])
def test_executor_virtual_neighbors(slots: int, eager_backend: Mock) -> None:
    """Real-center distances cannot bound the displaced sites' selection."""
    config = copy.deepcopy(SPIN_DATA)
    config["type_map"] = ["O"]
    config["spin"]["use_spin"] = [True]
    config["descriptor"]["sel"] = [slots]
    model = build(config)
    model = model.to(default_device()).train()
    # The opposing site crosses the cutoff in frame one. The farthest
    # owner carries a closer site in frame two. In frame three two real
    # atoms tie with the center's virtual site at the selection limit.
    coord = torch.zeros((3, 3, 3), dtype=dtype, device=default_device())
    coord[:, :, 0] = coord.new_tensor(
        [[0.0, 4.10, 7.0], [0.0, 3.7, 3.8], [0.0, 0.314, -0.314]]
    )
    spin = torch.zeros_like(coord)
    spin[:2, :, 0] = coord.new_tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    spin[2, :, 1] = 1.0
    atype = torch.zeros(coord.shape[:2], dtype=torch.int64, device=default_device())
    frames = slice(1, None) if slots == 1 else slice(1)
    coord, atype, spin = coord[frames], atype[frames], spin[frames]
    actual = forward_graph(
        model, coord, atype, spin=spin, executor=ModelExecutor(model)
    )
    eager_backend.assert_called_once()
    expected = forward_graph(model, coord, atype, spin=spin)
    if slots == 2:
        # Reverse the distant moment to move the second virtual neighbor
        # outside the cutoff without changing the real atom positions.
        outside = spin.clone()
        outside[:, 1] *= -1
        control = forward_graph(model, coord, atype, spin=outside)
        assert not torch.allclose(
            expected["atom_energy"][0, 0], control["atom_energy"][0, 0]
        )
    # Independent NumPy site energies in eV fix the selected neighbors.
    reference = coord.new_tensor(
        [
            [-0.7680491961712128, -0.7560961924218306, -0.7560961924218306],
            # At the central tie, the lower owner ID selects its own virtual
            # site and atom 1. Removing atom 2 gives the same NumPy reference.
            [-0.9657839338669808, -0.9657839338669808, -0.9657839338669808],
        ]
        if slots == 1
        else [[-1.014981860220109, -1.0151081932471733, -1.0151081932471733]]
    )
    torch.testing.assert_close(
        expected["atom_energy"][..., 0], reference, rtol=1e-10, atol=1e-10
    )
    for key in ("energy", "force", "force_mag", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-10, atol=1e-10)


def test_mapped_site_ties() -> None:
    """A local neighbor wins a tie against an image of an earlier owner."""
    config = copy.deepcopy(SPIN_DPA3_DATA)
    config["descriptor"]["repflow"].update(e_sel=2, a_sel=2)
    config["spin"]["virtual_scale"] = [-0.25]
    model = build(config).cpu().eval()
    coord = torch.zeros((4, 3), dtype=dtype)
    coord[:, 0] = torch.arange(4, dtype=coord.dtype)
    atype = torch.zeros(4, dtype=torch.long)
    spin = torch.zeros_like(coord)
    spin[:, 1] = -1.0
    cell = torch.diag(coord.new_tensor([4.0, 12.0, 12.0]))
    expected = forward_graph(
        model, coord[None], atype[None], spin=spin[None], box=cell[None]
    )

    # The last center sees both x=2 and x=4 at distance one. Its own
    # virtual site already occupies the first of the two mixed slots.
    images = torch.cat((coord, coord - cell[0], coord + cell[0]))
    mapping = torch.arange(4, dtype=torch.long).repeat(3)
    dst, src = torch.where(torch.cdist(coord, images).fill_diagonal_(torch.inf) <= 4.5)
    # Present images before local rows. Taking a prefix of the candidates
    # would discard the closer sites before the mixed selection.
    order = torch.argsort(src, descending=True)
    edges = torch.stack((src[order], dst[order]))

    def evaluate(mask: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = build_spin_graph(
            model,
            images,
            atype[mapping],
            spin[mapping],
            torch.tensor([len(images)]),
            torch.tensor([len(coord)]),
            edges,
            mask,
            mapping=mapping,
        )
        return GraphInputs.from_graph(
            batch.graph, batch.atype, n_local=None, spin=spin
        ).evaluate(model, {}, input_precision=images.dtype)

    result = evaluate(torch.ones_like(src, dtype=torch.bool))
    assert result["mask_mag"].all()
    torch.testing.assert_close(result["energy"], expected["energy"])
    torch.testing.assert_close(result["force"], expected["force"][0])
    torch.testing.assert_close(result["force_mag"], expected["force_mag"][0])
    prefix = torch.zeros_like(src, dtype=torch.bool)
    for center in range(len(coord)):
        positions = torch.where(edges[1] == center)[0]
        prefix[positions[: model.get_nsel()]] = True
    truncated = evaluate(prefix)
    assert not torch.allclose(result["energy"], truncated["energy"])


def test_periodic_site_derivatives() -> None:
    """A virtual center wraps independently of its physical energy center."""
    config = copy.deepcopy(SPIN_DPA3_DATA)
    config["spin"]["virtual_scale"] = [-0.314]
    model = build(config)
    model.cpu().train()
    coord = torch.tensor(
        [
            [
                [0.06, 0.98, 0.02],
                [4.2, 0.78, 0.1],
                [1.3, 1.01, 2.12],
                [1.4, 3.32, 2.11],
            ]
        ],
        dtype=dtype,
    )
    atype = torch.tensor([[0, 0, 1, 0]])
    spin = coord.new_tensor(
        [[[-2.0, 0.4, 0.3], [1.0, 0.2, 0.1], [0.15, -0.2, 0.2], [0.6, 0.6, 0.7]]]
    )
    box = coord.new_tensor([[[4.8, 0.1, 0.3], [0.21, 3.12, 0.1], [0.12, 0.3, 3.27]]])
    result = forward_graph(
        model, coord, atype, spin=spin, box=box, do_atomic_virial=True
    )

    # Differentiate the backbone with respect to the two sites separately.
    # At fixed spin their physical virial omits the virtual-site offset.
    scale = (-0.314 * (atype == 0).to(dtype))[..., None]
    shift = spin * scale
    sites = forward_graph(
        model.backbone_model,
        torch.cat((coord, coord + shift), dim=1),
        torch.cat((atype, atype + 2), dim=1),
        box,
        do_atomic_virial=True,
    )
    real, virtual = sites["force"].chunk(2, dim=1)
    first, second = sites["atom_virial"].chunk(2, dim=1)
    correction = (virtual[..., :, None] * shift[..., None, :]).flatten(-2)
    reference = {
        "atom_energy": sites["atom_energy"][:, : atype.shape[1]],
        "energy": sites["energy"],
        "force": real + virtual,
        "force_mag": virtual * scale,
        "atom_virial": first + second - correction,
        "virial": sites["virial"] - correction.sum(dim=1),
        "mask": sites["mask"][:, : atype.shape[1]],
        "mask_mag": scale != 0,
    }
    torch.testing.assert_close(result, reference, atol=1e-12, rtol=1e-12)

    def gradients(
        out: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor | None, ...]:
        loss = (
            out["force_mag"].square().mean()
            + out["force"].square().mean()
            + out["atom_virial"][:, 0].square().mean()
        )
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.autograd.grad(loss, params, allow_unused=True)

    torch.testing.assert_close(
        gradients(result), gradients(reference), atol=1e-12, rtol=1e-12
    )

    # The force of a coincident site pair cancels on its physical atom.
    # The two individual terms can dwarf all interatomic forces.
    zero = forward_graph(
        model,
        coord,
        atype,
        spin=torch.zeros_like(spin),
        box=box,
        do_atomic_virial=True,
    )
    torch.testing.assert_close(
        zero["force"].sum(1), torch.zeros_like(coord[:, 0]), atol=1e-9, rtol=0
    )
    torch.testing.assert_close(
        zero["atom_virial"].sum(1), zero["virial"], atol=1e-9, rtol=1e-12
    )

    # A finite offset on an isolated atom changes its magnetic energy
    # but contributes no physical strain, even away from the origin.
    isolated = forward_graph(
        model, coord[:, 1:2], atype[:, 1:2], spin=0.01 * spin[:, 1:2]
    )
    assert isolated["force_mag"].abs().max() > 0
    assert torch.all(isolated["virial"] == 0)


def test_executor_padded_spin_batch(eager_backend: Mock) -> None:
    """The traced training graph preserves padding and magnetic-force gradients."""
    model = _make_model().train()
    coord, atype, spin, box = _padded_frames(scale=1.0)
    eager = forward_graph(
        model, coord.clone().requires_grad_(True), atype, spin=spin, box=box
    )
    actual = forward_graph(
        model, coord, atype, box=box, spin=spin, executor=ModelExecutor(model)
    )
    eager_backend.assert_called_once()
    for key in (
        "atom_energy",
        "energy",
        "force",
        "force_mag",
        "virial",
        "mask",
        "mask_mag",
    ):
        torch.testing.assert_close(actual[key], eager[key], rtol=1e-10, atol=1e-10)
    assert actual["force_mag"].abs().max() > 0.0
    parameters = [p for p in model.parameters() if p.requires_grad]

    def gradients(result: dict[str, torch.Tensor]) -> tuple[torch.Tensor | None, ...]:
        return torch.autograd.grad(
            result["force_mag"].square().sum(), parameters, allow_unused=True
        )

    reference = gradients(eager)
    assert any(g is not None and g.count_nonzero() for g in reference)
    torch.testing.assert_close(gradients(actual), reference, rtol=1e-10, atol=1e-10)


def test_graph_export(tmp_path: Path) -> None:
    """A periodic site graph preserves Cartesian and magnetic derivatives."""
    coord, atype, spin, box = _periodic_frame()
    model = _make_model()
    path = tmp_path / "virtual.pt2"
    outputs = ("energy", "atom_energy", "force", "virial", "force_mag")
    request = execution.Request(outputs=outputs)
    deploy.freeze(model, path, entries=((request, execution.Target(default_device())),))
    frames = AtomicFrames(coord, atype, pbc=True, cell=box, conditions={"spin": spin})
    with infer.open_session(path) as session:
        actual = session.prepare(outputs=outputs)(frames)
    assert_energy_response(
        actual, forward_graph(model, coord, atype, spin=spin, box=box), outputs
    )


@pytest.mark.parametrize("child_protection", [None, 0.05])
def test_spin_hybrid_routes_explicit_env_protection(
    child_protection: float | None,
) -> None:
    """A child descriptor may override the shared environment protection."""
    descriptor = {
        "type": "se_e2_a",
        "sel": [4] if child_protection is None else [4, 4],
        "seed": 1,
        "rcut": 6.0,
        "rcut_smth": 5.5,
        "neuron": [4, 8],
        "axis_neuron": 2,
    }
    if child_protection is not None:
        descriptor["env_protection"] = child_protection
    config = {
        "type": "standard",
        "type_map": ["Fe"],
        "descriptor": {
            "type": "hybrid",
            "env_protection": 0.03,
            "list": [descriptor, {**descriptor, "exclude_types": [[0, 0]]}],
        },
        "fitting_net": {"type": "ener", "neuron": [8], "seed": 3},
        "spin": {"use_spin": [True], "virtual_scale": [0.2]},
        "pair_exclude_types": [[0, 1]],
    }
    original = copy.deepcopy(config)
    model = build(config)
    expected = 0.03 if child_protection is None else child_protection
    hybrid = model.get_descriptor()
    assert hybrid.get_env_protection() == expected
    assert hybrid.get_sel() == [4, 4]
    assert hybrid.descrpt_list[0].exclude_types == [(0, 1)]
    assert hybrid.descrpt_list[1].exclude_types == [(0, 1), (0, 0)]
    assert config == original

    # The archived mask also determines the exclusions after a portable
    # round trip, even if the input declared a different local exclusion.
    del original["descriptor"]["list"][1]["exclude_types"]
    unmasked = build(original).to(default_device()).eval()
    model = model.to(default_device()).eval()
    target_config = copy.deepcopy(config)
    target_config["atom_exclude_types"] = [0]
    target_config["descriptor"].pop("env_protection")
    for leaf in target_config["descriptor"]["list"]:
        leaf.pop("env_protection", None)
    apply_checkpoint_defaults(target_config, config, restart=True)
    target = build(target_config).to(default_device()).eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=dtype, device=default_device()
    )
    inputs = {
        "coord": coord,
        "atype": torch.zeros_like(coord[..., 0], dtype=torch.long),
        "spin": torch.ones_like(coord),
    }
    assert not torch.allclose(
        forward_graph(model, **inputs)["energy"],
        forward_graph(unmasked, **inputs)["energy"],
    )
    for source in (unmasked, model):
        target.load_state_dict(source.state_dict())
        assert (
            target.get_fitting_net().exclude_types
            == source.get_fitting_net().exclude_types
        )
        restored = BaseModel.deserialize(target.serialize()).to(default_device()).eval()
        torch.testing.assert_close(
            forward_graph(restored, **inputs), forward_graph(source, **inputs)
        )
