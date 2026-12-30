# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare virtual-spin checkpoints and exported models with the same eager weights."""

import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.infer import (
    DeepPot,
)
from deepmd.pt_expt.export.metadata import (
    archive_metadata,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
)
from deepmd.pt_expt.infer.deep_eval import (
    DeepEval,
)
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ..model.test_spin_ener_model import (
    SPIN_DPA3_DATA,
)
from .test_deep_eval_metadata_only import (
    _strip_extra_model_json,
)

SPIN_CONFIG = {
    "type_map": ["Ni", "O"],
    "descriptor": {
        "type": "se_atten",
        "sel": 30,
        "rcut_smth": 2.0,
        "rcut": 6.0,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "attn": 5,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": True,
        "temperature": 1.0,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5, 5],
        "resnet_dt": True,
        "seed": 1,
    },
    "spin": {
        "use_spin": [True, False],
        "virtual_scale": [0.3140, 0.0],
    },
}

COORD = np.array(
    [
        12.83,
        2.56,
        2.18,
        12.09,
        2.87,
        2.74,
        0.25,
        3.32,
        1.68,
        3.36,
        3.00,
        1.81,
        3.51,
        2.51,
        2.60,
        4.27,
        3.22,
        1.56,
    ],
    dtype=np.float64,
)
SPIN = np.array(
    [
        0.13,
        0.02,
        0.03,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.14,
        0.10,
        0.12,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)
ATYPE = [0, 1, 1, 0, 1, 1]
BOX = np.array([13.0, 0.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 13.0], dtype=np.float64)


def _assert_fitting_output_defs_match(
    model: SpinEnergyModel, evaluator: DeepEval
) -> None:
    """The archive describes physical fitting outputs without the internal mask."""
    model_defs = model.model_output_def().def_outp.get_data()
    archived = evaluator._model_output_def.def_outp.get_data()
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


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "conditioned"])
def spin_model(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[SpinEnergyModel, Path, dict]:
    """Build the checkpoint and portable record from a single set of weights."""
    config = copy.deepcopy(SPIN_CONFIG)
    if request.param:
        config["fitting_net"].update(numb_fparam=1, default_fparam=[0.5], numb_aparam=2)
    record = get_model_dp(copy.deepcopy(config)).serialize()
    model = SpinEnergyModel.deserialize(copy.deepcopy(record)).to(env.DEVICE).eval()
    path = tmp_path_factory.mktemp("spin") / "model.pt"
    wrapper = ModelState(model, model_params=copy.deepcopy(config))
    torch.save({"model": wrapper.state_dict()}, path)
    return model, path, {"model": record, "model_def_script": config}


def test_virtual_site_metadata() -> None:
    """Physical types and virtual scales share the site graph's selection limit."""
    config = copy.deepcopy(SPIN_CONFIG)
    config["spin"]["virtual_scale"] = 0.25
    model = SpinEnergyModel.deserialize(get_model_dp(config).serialize())
    metadata = archive_metadata(model)
    assert metadata["spin_scheme"] == "deepspin"
    assert metadata["bounded_neighbors"]
    assert metadata["graph_selection_limit"] == model.backbone_model.get_nsel()
    assert metadata["graph_reads_displacements"]
    assert metadata["type_map"] == ["Ni", "O"]
    assert metadata["virtual_scale"] == [0.25, 0.0]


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
    model = SpinEnergyModel.deserialize(record).to(env.DEVICE).eval()
    checkpoint = tmp_path / "spin.pt"
    wrapper = ModelState(model, model_params=config)
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    dp = DeepPot(str(checkpoint), neighbor_list=neighbors)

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


@pytest.mark.parametrize("suffix", [".pte", ".pt2"])
def test_spin_inference(
    spin_model: tuple[SpinEnergyModel, Path, dict],
    suffix: str,
    request: pytest.FixtureRequest,
) -> None:
    """Both magnetic forces and atomic virials follow the physical atom order."""
    model, checkpoint, data = spin_model
    output = checkpoint.with_suffix(suffix)
    deserialize_to_file(str(output), copy.deepcopy(data))

    direct = DeepPot(str(checkpoint))
    frozen = DeepPot(str(output))
    _assert_fitting_output_defs_match(model, frozen.deep_eval)
    natoms = len(ATYPE)
    conditioned = bool(model.get_dim_aparam())
    ap = np.linspace(0.0, 0.5, 2 * natoms) if conditioned else None
    for dp in (direct, frozen):
        metadata = dp.deep_eval.metadata
        assert metadata["lower_input_kind"] == "graph"
        assert metadata["spin_scheme"] == "deepspin"
        assert metadata["bounded_neighbors"]
        assert dp.has_spin and dp.use_spin == [True, False]
        assert dp.has_default_fparam() is conditioned
        with pytest.raises(ValueError, match="no `spin` argument was provided"):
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

    assert frozen.get_ntypes_spin() == 0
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
        eager = direct.eval(coord, box, atype, atomic=True, spin=spin, aparam=ap)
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
        keys = (
            "energy",
            "force",
            "virial",
            "atom_energy",
            "atom_virial",
            "force_mag",
            "mask_mag",
        )
        for key, actual, expected in zip(keys, observed, eager, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                actual,
                reference[key].detach().cpu().numpy(),
                rtol=1e-10,
                atol=1e-10,
                err_msg=key,
            )
        reduced = frozen.eval(coord, box, atype, spin=spin, aparam=ap)
        for actual, expected in zip(reduced, observed[:3] + observed[5:], strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    if suffix == ".pte" and not conditioned:
        meta = checkpoint.with_name("metadata_only.pte")
        _strip_extra_model_json(output, meta)
        metadata = DeepPot(str(meta))
        assert metadata.has_spin == frozen.has_spin
        assert metadata.use_spin == frozen.use_spin
        assert metadata.get_ntypes_spin() == frozen.get_ntypes_spin()
        _assert_fitting_output_defs_match(model, metadata.deep_eval)
        # A bitwise comparison of two loads requires a fixed CUDA reduction order.
        request.getfixturevalue("deterministic_reductions")
        full = frozen.eval(COORD, BOX, ATYPE, atomic=True, spin=SPIN)
        other = metadata.eval(COORD, BOX, ATYPE, atomic=True, spin=SPIN)
        for actual, expected in zip(other, full, strict=True):
            np.testing.assert_array_equal(actual, expected)
