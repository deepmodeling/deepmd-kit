# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-block FFN depth in the DPA4 descriptor."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.utils.argcheck import (
    normalize,
)

from ...dpa4_fixtures import (
    dpa4_model_config,
)

# === Per-block FFN schedules ===


def make_descriptor(**overrides) -> DescrptDPA4:
    """Build a small float64 DPA4 descriptor two blocks tall by default."""
    kwargs = {
        "ntypes": 2,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "l_schedule": [2, 2],
        "mmax": 1,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "seed": 42,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs)


def make_inputs(
    seed: int = 5, nf: int = 1, nloc: int = 6, nnei: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return coordinates, types and a padded gas-phase neighbor list.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Coordinates with shape ``(nf, nloc, 3)``, types with shape
        ``(nf, nloc)``, and neighbors with shape ``(nf, nloc, nnei)``.
    """
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 3.5, size=(nf, nloc, 3))
    atype = rng.integers(0, 2, size=(nf, nloc))
    nlist = -np.ones((nf, nloc, nnei), dtype=np.int64)
    for frame in range(nf):
        dist = np.linalg.norm(
            coord[frame][:, None, :] - coord[frame][None, :, :], axis=-1
        )
        for atom in range(nloc):
            neighbors = [
                (dist[atom, other], other)
                for other in range(nloc)
                if other != atom and dist[atom, other] < 4.0
            ]
            neighbors.sort()
            for slot, (_, other) in enumerate(neighbors[:nnei]):
                nlist[frame, atom, slot] = other
    return coord, atype, nlist


def run_forward(
    descriptor: DescrptDPA4, inputs: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> np.ndarray:
    """Return the descriptor output of one forward pass."""
    coord, atype, nlist = inputs
    nf = atype.shape[0]
    return descriptor.call(coord.reshape(nf, -1), atype, nlist, mapping=None)[0]


def first_mismatch(left: Any, right: Any, path: str = "root") -> str | None:
    """Return the path of the first differing leaf of two serialized trees."""
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return f"{path}: keys {sorted(left)} != {sorted(right)}"
        for key in left:
            found = first_mismatch(left[key], right[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return f"{path}: length {len(left)} != {len(right)}"
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            found = first_mismatch(a, b, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        same = np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True)
    else:
        same = left == right
    return None if same else f"{path}: {left!r} != {right!r}"


def array_elements(node: Any) -> int:
    """Count the elements of every array in a serialized tree."""
    if isinstance(node, dict):
        return sum(array_elements(value) for value in node.values())
    if isinstance(node, (list, tuple)):
        return sum(array_elements(value) for value in node)
    if isinstance(node, np.ndarray):
        return int(node.size)
    return 0


def ffn_elements(block: Any) -> int:
    """Count the serialized elements of the FFN subblocks of one block."""
    return sum(array_elements(ffn.serialize()) for ffn in block.ffns)


def test_identical_list_reproduces_integer_path() -> None:
    """An all-equal list yields the same parameters and outputs as the integer.

    The serialized config echoes the option form the user wrote, so only the
    parameter tree and the forward output are compared here.
    """
    as_integer = make_descriptor(ffn_blocks=2)
    as_list = make_descriptor(ffn_blocks=[2, 2])
    assert (
        first_mismatch(
            as_list.serialize()["@variables"], as_integer.serialize()["@variables"]
        )
        is None
    )
    inputs = make_inputs()
    assert np.array_equal(run_forward(as_list, inputs), run_forward(as_integer, inputs))


def test_rising_schedule_with_per_block_depth_builds_and_runs() -> None:
    """A per-block depth on a rising degree schedule builds and forwards."""
    descriptor = make_descriptor(
        l_schedule=[2, 3, 4, 4],
        n_blocks=4,
        ffn_blocks=[1, 1, 2, 2],
    )
    assert descriptor.ffn_blocks == [1, 1, 2, 2]
    assert descriptor.ffn_block_schedule == [1, 1, 2, 2]
    assert [len(block.ffns) for block in descriptor.blocks] == [1, 1, 2, 2]
    inputs = make_inputs()
    out = run_forward(descriptor, inputs)
    assert out.shape == (
        inputs[1].shape[0],
        inputs[1].shape[1],
        descriptor.get_dim_out(),
    )
    assert np.isfinite(out).all()


def test_doubled_depth_doubles_the_ffn_parameters() -> None:
    """Under one geometry, two stages cost exactly twice one stage."""
    descriptor = make_descriptor(l_schedule=[2, 2], ffn_blocks=[1, 2])
    shallow, deep = descriptor.blocks
    assert [len(block.ffns) for block in (shallow, deep)] == [1, 2]
    shallow_stage = array_elements(shallow.ffns[0].serialize())
    deep_stages = [array_elements(ffn.serialize()) for ffn in deep.ffns]
    assert deep_stages == [shallow_stage, shallow_stage]
    assert ffn_elements(deep) == 2 * ffn_elements(shallow)


def test_moe_routes_follow_the_per_block_schedule() -> None:
    """Mixture-of-experts units keep the block order under a non-uniform depth.

    The expert route slices the FFN units of a block out of one flat unit
    list, so the per-block depth must line up with that list's order.
    """
    descriptor = make_descriptor(
        l_schedule=[2, 3, 4, 4], ffn_blocks=[1, 1, 2, 2], moe={"n_experts": 2}
    )
    block_units = [ffn for block in descriptor.blocks for ffn in block.ffns]
    assert descriptor._n_block_units() == len(block_units) == 6
    assert descriptor._expert_units()[: len(block_units)] == block_units
    assert np.isfinite(run_forward(descriptor, make_inputs())).all()


def test_ffn_neurons_sets_the_hidden_width_independently() -> None:
    """``ffn_neurons`` fixes the FFN hidden width regardless of the depth."""
    descriptor = make_descriptor(ffn_neurons=32, ffn_blocks=[1, 3])
    widths = {ffn.hidden_channels for block in descriptor.blocks for ffn in block.ffns}
    assert widths == {32}


def test_serialize_roundtrip_keeps_the_schedule() -> None:
    """The rebuilt descriptor restores the per-block depth and its outputs."""
    descriptor = make_descriptor(l_schedule=[2, 3, 4, 4], ffn_blocks=[1, 1, 2, 2])
    rebuilt = DescrptDPA4.deserialize(descriptor.serialize())
    assert rebuilt.ffn_blocks == [1, 1, 2, 2]
    assert rebuilt.ffn_block_schedule == [1, 1, 2, 2]
    assert [len(block.ffns) for block in rebuilt.blocks] == [1, 1, 2, 2]
    assert first_mismatch(rebuilt.serialize(), descriptor.serialize()) is None
    inputs = make_inputs()
    assert np.array_equal(run_forward(rebuilt, inputs), run_forward(descriptor, inputs))


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("radial_embedding.net.0.matrix", r"RadialMLP.*0\.matrix"),
        ("blocks.0.so2_conv.adamw_attn_logit_w", "SO2Convolution.*adamw_attn_logit_w"),
    ],
)
def test_descriptor_requires_configured_weights(key: str, reason: str) -> None:
    """Every active projection must restore its trained weights."""
    data = make_descriptor(n_atten_head=1).serialize()
    del data["@variables"][key]
    with pytest.raises(ValueError, match=reason):
        DescrptDPA4.deserialize(data)


def test_model_config_reaches_the_block_list() -> None:
    """A normalized model config carries the schedule into the built blocks.

    This is the path a training or freeze entry point takes: the config is
    normalized, the model is built once, and the per-block depth is already
    resolved in the module graph that the export consumes.
    """
    model_config = dpa4_model_config()
    model_config["type"] = "standard"
    model_config["descriptor"]["l_schedule"] = [2, 3, 4, 4]
    model_config["descriptor"]["ffn_blocks"] = [1, 1, 2, 2]
    config = normalize(
        {
            "model": model_config,
            "learning_rate": {"start_lr": 1e-3},
            "loss": {},
            "training": {"training_data": {"systems": ["x"]}, "numb_steps": 1},
        }
    )
    model = get_model(config["model"])
    descriptor = model.atomic_model.descriptor
    assert descriptor.ffn_blocks == [1, 1, 2, 2]
    assert [len(block.ffns) for block in descriptor.blocks] == [1, 1, 2, 2]
    rebuilt = type(model).deserialize(model.serialize())
    assert rebuilt.atomic_model.descriptor.ffn_block_schedule == [1, 1, 2, 2]
