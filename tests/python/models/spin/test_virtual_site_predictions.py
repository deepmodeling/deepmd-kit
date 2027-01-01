# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual-site predictions with periodic images and explicit atomic conditions."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import torch

from deepmd.atomistic.cell import (
    normalize_coord,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.neighbor.local.dense import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.options.model.composition import (
    model_args,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.geometry.spin import (
    build_spin_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_DATA,
)
from tests.cases.data.water import (
    water_inputs,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)
from tests.python.models.statistics.cache_checks import (
    check_cached_statistics,
)

_FIELDS = ("energy", "atom_energy", "mask_mag")


def _conditioned_config() -> dict:
    config = deepcopy(SPIN_DATA)
    config["fitting_net"].update(numb_fparam=2, numb_aparam=3)
    return config


def _conditions(
    config: dict, atype: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    head = config["fitting_net"]
    frame = rng.normal(size=(len(atype), head["numb_fparam"]))
    atom = rng.normal(size=(*atype.shape, head["numb_aparam"]))
    return frame.astype(GLOBAL_NP_FLOAT_PRECISION), atom.astype(
        GLOBAL_NP_FLOAT_PRECISION
    )


def _spin_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords, _, box = water_inputs()
    atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int32)
    spin = np.array(
        [
            [0.50, 0.30, 0.20],
            [0.40, 0.25, 0.15],
            [0.10, 0.05, 0.08],
            [0.12, 0.07, 0.09],
            [0.45, 0.35, 0.28],
            [0.11, 0.06, 0.03],
        ],
        dtype=GLOBAL_NP_FLOAT_PRECISION,
    )
    return coords, atype, box, spin[None]


def test_conditioned_spin_predictions() -> None:
    config = _conditioned_config()
    model = build(model_args().normalize_value(config))
    assert model.get_type_map() == config["type_map"]
    assert model.get_dim_fparam() == 2 and model.get_dim_aparam() == 3
    assert model.do_grad_r("energy") and model.do_grad_c("energy")
    assert set(_FIELDS) <= model.translated_output_def().keys()
    coord, atype, box, spin = _spin_inputs()
    frame, atom = _conditions(config, atype, np.random.default_rng(42))
    output = forward_graph(
        model,
        to_torch_tensor(coord),
        to_torch_tensor(atype),
        spin=to_torch_tensor(spin),
        box=to_torch_tensor(box),
        fparam=to_torch_tensor(frame),
        aparam=to_torch_tensor(atom),
    )
    assert_predictions("spin", {key: output[key] for key in _FIELDS})


def test_external_candidates_include_displaced_site() -> None:
    """A physical atom outside the cutoff can have a virtual site inside it."""
    config = _conditioned_config()
    model = build(model_args().normalize_value(config))
    coord, atype, box, spin = _spin_inputs()
    frame, atom = _conditions(config, atype, np.random.default_rng(42))
    coord[0, 1] = coord[0, 0] - [4.10, 0.0, 0.0]
    spin[0, 1] = [1.0, 0.0, 0.0]
    centers = normalize_coord(coord, box.reshape(-1, 3, 3))
    scale = np.abs(config["spin"]["virtual_scale"]).max()
    radius = (
        config["descriptor"]["rcut"] + 2 * scale * np.linalg.norm(spin, axis=-1).max()
    )
    positions, types, owners = extend_coord_with_ghosts(centers, atype, box, radius)
    images = positions.reshape(-1, 3)
    distance = np.linalg.norm(images - centers[0, :, None], axis=-1)
    dst, src = np.nonzero(distance <= radius)
    moments = to_torch_tensor(spin[0, owners[0]])
    types = to_torch_tensor(types[0])
    nloc = atype.shape[1]
    batch = build_spin_graph(
        model,
        to_torch_tensor(images),
        types,
        moments,
        types.new_tensor([types.numel()]),
        types.new_tensor([nloc]),
        to_torch_tensor(np.stack((src, dst))),
        to_torch_tensor(np.ones(len(src), dtype=bool)),
    )
    # The 0.314 angstrom shift moves atom 1's virtual site inside 4 angstrom.
    graph = batch.graph
    src, dst = graph.edge_index
    pair = (dst == 0) & (src == nloc + 1) & graph.edge_mask
    torch.testing.assert_close(
        graph.edge_vec[pair],
        graph.edge_vec.new_tensor([[-3.786, 0, 0]]),
        atol=1e-6,
        rtol=0,
    )
    inputs = GraphInputs.from_graph(
        graph,
        batch.atype,
        n_local=graph.n_local,
        spin=moments,
        fparam=to_torch_tensor(frame),
        aparam=to_torch_tensor(atom[0, owners[0]]),
    )
    output = inputs.evaluate(model, {})
    assert_predictions("spin-images", {key: output[key] for key in _FIELDS})
    direct = forward_graph(
        model,
        to_torch_tensor(coord),
        to_torch_tensor(atype),
        spin=to_torch_tensor(spin),
        box=to_torch_tensor(box),
        fparam=to_torch_tensor(frame),
        aparam=to_torch_tensor(atom),
    )
    torch.testing.assert_close(
        output["atom_energy"][:nloc], direct["atom_energy"][0], rtol=1e-10, atol=1e-10
    )


def test_spin_statistics(tmp_path: Path) -> None:
    """Restore frame, site and energy statistics without sampling."""
    config = _conditioned_config()
    coord, atype, box, spin = _spin_inputs()
    rng = np.random.default_rng(42)
    types = np.repeat(atype, 3, axis=0)
    sample = {
        "coord": rng.normal(size=(3, 6, 3)),
        "atype": types,
        "atype_ext": types,
        "box": np.tile(box.reshape(1, 3, 3), (3, 1, 1)),
        "natoms": np.array([[6, 6, 3, 3, 0]] * 3, dtype=np.int32),
        "energy": rng.normal(size=(3, 1)),
        "find_energy": np.float32(1.0),
        "spin": rng.normal(size=(3, 6, 3)),
        "find_fparam": np.float32(1.0),
        "find_aparam": np.float32(1.0),
    }
    sample["fparam"], sample["aparam"] = _conditions(config, types, rng)
    inputs = {"coord": coord, "atype": atype, "spin": spin, "box": box}
    inputs["fparam"], inputs["aparam"] = _conditions(config, atype, rng)
    check_cached_statistics(config, sample, inputs, ("energy", "atom_energy"), tmp_path)
