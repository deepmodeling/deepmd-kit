# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare virtual-spin checkpoints and exported models with the same eager weights."""

import copy
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.config.factory import get_model as get_model_dp
from deepmd.execution.bindings.models import (
    SpinModel,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.export.serialization import (
    deserialize_to_file,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)

from ...cases.models.spin import (
    ATYPE,
    BOX,
    COORD,
    SPIN,
    SPIN_CONFIG,
)
from ...cases.models.virtual_spin import (
    SPIN_DPA3_DATA,
)
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
)
from ..support.energy import (
    OUTPUT_NAMES,
)
from .metadata import (
    strip_extra,
)


def _assert_fitting_output_defs_match(
    model: SpinModel, evaluator: InferenceSession
) -> None:
    """The archive describes physical fitting outputs without the internal mask."""
    model_defs = model.model_output_def().def_outp
    archived = evaluator.output_def.def_outp
    assert model_defs.keys() - {"mask"} == archived.keys()
    attrs = (
        "shape",
        "reducible",
        "r_differentiable",
        "c_differentiable",
        "atomic",
        "query",
        "category",
        "r_hessian",
        "magnetic",
        "intensive",
    )
    for name, field in archived.items():
        for attr in attrs:
            assert getattr(field, attr) == getattr(model_defs[name], attr)


@pytest.mark.parametrize("use_ase", [False, True])
def test_periodic_site_ties(tmp_path: Path, use_ase: bool) -> None:
    """The physical image determines priority even when a site crosses a face."""
    neighbors = None
    if use_ase:
        ase = pytest.importorskip("ase.neighborlist")
        neighbors = ase.NewPrimitiveNeighborList(cutoffs=4.0)
    config = copy.deepcopy(SPIN_DPA3_DATA)
    config["descriptor"]["repflow"].update(e_sel=2, a_sel=2)
    config["spin"]["virtual_scale"] = [1.0]
    record = get_model_dp(copy.deepcopy(config)).serialize()
    model = SpinModel.deserialize(record).to(env.DEVICE).eval()
    checkpoint = tmp_path / "spin.pt"
    _save_pt_checkpoint(model, config, str(checkpoint))

    # At x=2 the last slot is tied between x=1 (an image of virtual
    # site 0) and x=3 (local virtual site 2). Moving the first owner by
    # one cell preserves the tie. A smaller displacement breaks it.
    coord = torch.zeros((9, 3, 3), dtype=torch.float64, device=env.DEVICE)
    coord[:3, :, 0] = coord.new_tensor(
        [[31.5, 2, 4], [-0.5, 2, 4], [-0.5 + 2**-23, 2, 4]]
    )
    spin = torch.zeros_like(coord)
    spin[:3] = coord.new_tensor([[1.5, 0, 0], [0, 0.5, 0], [-1, 0, 0]])
    box = (32 * torch.eye(3, device=env.DEVICE, dtype=coord.dtype)).repeat(
        len(coord), 1, 1
    )
    # The image of atom 2 in shell 1 precedes atom 0 in shell 2 at
    # distance 2.5. When site 2 is virtual, the partner of center 1
    # determines whether the real image of atom 0 also qualifies.
    coord[3:6] = coord.new_tensor([[31.5, 31, 0], [1, 1, 0], [30.5, 1, 0]])
    spin[3:6, :, 2] = 0.5
    coord[4:6, 2, 2] = 0.5
    spin[4:6, 2, 2] = -0.5
    spin[4:6, 1] = coord.new_tensor([[0.25, 0, 0], [-0.25, 0, 0]])
    # The left-handed cell has four tied self-images. An integer shift
    # in a skew cell must leave the owner on the same primary-cell face.
    coord[6, :, 2] = coord.new_tensor([1, 6, 11])
    spin[6] = coord.new_tensor([0, 0, 0.5])
    box[6] = coord.new_tensor([[0, 3, 0], [3, 0, 0], [0, 0, 16]])
    coord[7:, :, 0] = coord.new_tensor([0, 2, 4])
    spin[7:] = spin[0]
    spin[7:, 0, 0] = 1.0
    box[7:] = coord.new_tensor([[26, 2, -3], [1, 23, 0], [1, -8, 12]])
    coord[8, 0] = box[8, 1]
    types = torch.zeros(coord.shape[:2], dtype=torch.long, device=env.DEVICE)
    graph = model.build_site_graph(coord, types, spin, box, None).graph
    src, dst = graph.edge_index
    for frame, last in enumerate([5, 5, 3, 2, 0, 5]):
        base = 6 * frame
        assert src[dst == base + 1].tolist() == [base + 4, base + last]
    torch.testing.assert_close(
        graph.edge_vec[dst == 36][1], coord.new_tensor([0, -3, 0])
    )
    for base in (42, 48):
        assert src[dst == base + 1].tolist() == [base + 4, base + 3]

    expected = model(coord, types, spin, box, do_atomic_virial=True)
    with DeepPot(checkpoint, neighbor_list=neighbors) as dp:
        actual = dp.eval(
            coord.float().cpu().numpy(),
            box.cpu().numpy(),
            [0, 0, 0],
            spin=spin.cpu().numpy(),
            atomic=True,
        )
    keys = ("energy", "force", "virial", "atom_energy", "force_mag")
    for value, key in zip(actual[:4] + actual[5:6], keys, strict=True):
        np.testing.assert_allclose(
            value, expected[key].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
        )
    # The two site partitions can differ by a lattice translation.
    np.testing.assert_allclose(actual[4].sum(1), actual[2], atol=1e-10)
    torch.testing.assert_close(expected["atom_virial"].sum(1), expected["virial"])


@dataclass(frozen=True)
class SpinCase:
    model: SpinModel
    path: Path
    record: dict
    aparam: np.ndarray | None
    frames: list[tuple]
    source: list[tuple[np.ndarray, ...]]
    checkpoint: list[tuple[np.ndarray, ...]]


def _check_spin_inputs(dp: DeepPot, ap: np.ndarray | None) -> None:
    conditioned = ap is not None
    metadata = dp.metadata
    assert metadata["lower_input_kind"] == "graph"
    assert metadata["spin_scheme"] == "deepspin"
    assert metadata["bounded_neighbors"]
    assert dp.has_spin and dp.use_spin == [True, False]
    assert dp.has_default_fparam() is conditioned
    with pytest.raises(ValueError, match="spin must be provided"):
        dp.eval(COORD, BOX, ATYPE, aparam=ap)
    if conditioned:
        with pytest.raises(ValueError, match="aparam is required"):
            dp.eval(COORD, BOX, ATYPE, spin=SPIN)
        inputs = COORD, BOX, ATYPE
        default = dp.eval(*inputs, spin=SPIN, aparam=ap)
        explicit = dp.eval(*inputs, spin=SPIN, aparam=ap, fparam=[0.5])
        for actual, expected in zip(default, explicit, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-10)
        for kwargs in ({"aparam": ap + 0.5}, {"aparam": ap, "fparam": [1.0]}):
            energy = dp.eval(*inputs, spin=SPIN, **kwargs)[0]
            assert not np.allclose(energy, default[0])


def _spin_case(directory: Path, *, conditioned: bool) -> SpinCase:
    """Share predictions from the original weights and the reloaded checkpoint."""
    config = copy.deepcopy(SPIN_CONFIG)
    if conditioned:
        config["fitting_net"].update(numb_fparam=1, default_fparam=[0.5], numb_aparam=2)
    record = get_model_dp(copy.deepcopy(config)).serialize()
    model = SpinModel.deserialize(copy.deepcopy(record)).to(env.DEVICE).eval()
    path = directory / "model.pt"
    _save_pt_checkpoint(model, copy.deepcopy(config), str(path))
    ap = np.linspace(0.0, 0.5, 2 * len(ATYPE)) if conditioned else None
    frames = [(COORD, BOX, ATYPE, SPIN), (COORD, None, ATYPE, SPIN)]
    if not conditioned:
        # A virtual site lies inside the cutoff although its owner lies
        # outside. The small periodic cell also requires a second image.
        pair = np.array([0.0, 0.0, 0.0, 6.1, 0.0, 0.0])
        moments = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
        cell = np.diag([6.2, 13.0, 13.0]).reshape(-1)
        frames.extend(
            [
                (pair[:3], None, [0], moments[:3]),
                (pair, None, [0, 0], moments),
                (pair, cell, [0, 0], -moments),
            ]
        )
    source = []
    keys = (*OUTPUT_NAMES, "force_mag", "mask_mag")
    for coord, box, atype, spin in frames:
        natoms = len(atype)
        reference = model(
            torch.as_tensor(
                coord.reshape(1, natoms, 3), device=env.DEVICE
            ).requires_grad_(),
            torch.tensor([atype], dtype=torch.long, device=env.DEVICE),
            torch.as_tensor(spin.reshape(1, natoms, 3), device=env.DEVICE),
            None if box is None else torch.as_tensor(box[None], device=env.DEVICE),
            fparam=torch.tensor([[0.5]], device=env.DEVICE, dtype=torch.float64)
            if conditioned
            else None,
            aparam=torch.as_tensor(ap.reshape(1, natoms, 2), device=env.DEVICE)
            if conditioned
            else None,
            do_atomic_virial=True,
        )
        source.append(tuple(reference[key].detach().cpu().numpy() for key in keys))
    with DeepPot(path) as direct:
        _check_spin_inputs(direct, ap)
        checkpoint = [
            direct.eval(coord, box, atype, atomic=True, spin=spin, aparam=ap)
            for coord, box, atype, spin in frames
        ]
    data = {"model": record, "model_def_script": config}
    return SpinCase(model, path, data, ap, frames, source, checkpoint)


@pytest.fixture(scope="module")
def plain_spin(tmp_path_factory: pytest.TempPathFactory) -> SpinCase:
    return _spin_case(tmp_path_factory.mktemp("spin"), conditioned=False)


@pytest.fixture(scope="module")
def conditioned_spin(tmp_path_factory: pytest.TempPathFactory) -> SpinCase:
    return _spin_case(tmp_path_factory.mktemp("conditioned"), conditioned=True)


def _freeze(case: SpinCase, suffix: str) -> Path:
    output = case.path.with_suffix(suffix)
    deserialize_to_file(str(output), copy.deepcopy(case.record))
    return output


@pytest.fixture(scope="module")
def plain_pte(plain_spin: SpinCase) -> Path:
    return _freeze(plain_spin, ".pte")


def _check_spin_inference(case: SpinCase, frozen: DeepPot) -> None:
    """Both magnetic forces and atomic virials follow the physical atom order."""
    _assert_fitting_output_defs_match(case.model, frozen.session)
    ap = case.aparam
    _check_spin_inputs(frozen, ap)
    assert frozen.get_ntypes_spin() == 0
    for frame, source, direct in zip(
        case.frames, case.source, case.checkpoint, strict=True
    ):
        coord, box, atype, spin = frame
        natoms = len(atype)
        observed = frozen.eval(coord, box, atype, atomic=True, spin=spin, aparam=ap)
        assert [value.shape for value in observed] == [
            (1, 1),
            (1, natoms, 3),
            (1, 9),
            (1, natoms, 1),
            (1, natoms, 9),
            (1, natoms, 3),
            (1, natoms, 1),
        ]

        np.testing.assert_allclose(
            observed[4].sum(axis=1), observed[2], rtol=1e-10, atol=1e-10
        )
        keys = (*OUTPUT_NAMES, "force_mag", "mask_mag")
        for key, actual, eager, checkpoint in zip(
            keys, observed, source, direct, strict=True
        ):
            for reference in (eager, checkpoint):
                np.testing.assert_allclose(
                    actual, reference, rtol=1e-10, atol=1e-10, err_msg=key
                )
        reduced = frozen.eval(coord, box, atype, spin=spin, aparam=ap)
        for actual, expected in zip(reduced, observed[:3] + observed[5:], strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_spin_inference_pte(plain_spin: SpinCase, plain_pte: Path) -> None:
    with DeepPot(plain_pte) as dp:
        _check_spin_inference(plain_spin, dp)


def test_spin_inference_pt2(plain_spin: SpinCase) -> None:
    with DeepPot(_freeze(plain_spin, ".pt2")) as dp:
        _check_spin_inference(plain_spin, dp)


@pytest.mark.parametrize("suffix", [".pte", ".pt2"])
def test_conditioned_spin_inference(conditioned_spin: SpinCase, suffix: str) -> None:
    with DeepPot(_freeze(conditioned_spin, suffix)) as dp:
        _check_spin_inference(conditioned_spin, dp)


def test_spin_metadata_only_pte(
    plain_spin: SpinCase,
    plain_pte: Path,
    tmp_path: Path,
    deterministic_reductions: None,
) -> None:
    stripped = tmp_path / "stripped.pte"
    strip_extra(plain_pte, stripped)
    with DeepPot(plain_pte) as frozen, DeepPot(stripped) as metadata:
        assert metadata.has_spin == frozen.has_spin
        assert metadata.use_spin == frozen.use_spin
        assert metadata.get_ntypes_spin() == frozen.get_ntypes_spin()
        _assert_fitting_output_defs_match(plain_spin.model, metadata.session)
        full = frozen.eval(COORD, BOX, ATYPE, atomic=True, spin=SPIN)
        other = metadata.eval(COORD, BOX, ATYPE, atomic=True, spin=SPIN)
        for actual, expected in zip(other, full, strict=True):
            np.testing.assert_array_equal(actual, expected)
