# SPDX-License-Identifier: LGPL-3.0-or-later
"""Focused tests for TF2 DPA4 descriptor trainable and trackable state."""

import os

import numpy as np
import pytest

if os.environ.get("DP_TEST_TF2_ONLY") != "1":
    pytest.skip(
        "TF2 tests require DP_TEST_TF2_ONLY=1",
        allow_module_level=True,
    )

from deepmd._vendors import ndtensorflow as xp
from deepmd.dpmodel.array_api import (
    xp_uniform,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
)
from deepmd.tf2.common import (
    to_tf_tensor,
    wrap_tensor,
)
from deepmd.tf2.descriptor.dpa4 import (
    DescrptDPA4,
    DynamicRadialDegreeMixer,
    _iter_object_tree,
)
from deepmd.tf2.env import (
    tf,
)


def _make_trainable_descriptor(basis_type: str = "bessel") -> DescrptDPA4:
    """Build a small descriptor that enables the optional trainable leaves."""
    return DescrptDPA4(
        ntypes=2,
        sel=4,
        rcut=4.0,
        channels=4,
        n_radial=4,
        basis_type=basis_type,
        lmax=1,
        mmax=1,
        n_blocks=1,
        grid_branch=0,
        layer_scale=True,
        message_node_so3=True,
        random_gamma=False,
        precision="float64",
        trainable=True,
        seed=20260711,
    )


def _assert_optional_weights_are_tracked(descriptor: DescrptDPA4) -> None:
    """Assert optional DPA4 variables are trainable TensorFlow trackables."""
    modules = list(_iter_object_tree(descriptor))
    tracked_ids = {id(variable) for variable in descriptor.trainable_variables}

    frame_modules = [
        module
        for module in modules
        if type(module).__name__ in {"FrameContract", "FrameExpand"}
    ]
    assert {type(module).__name__ for module in frame_modules} == {
        "FrameContract",
        "FrameExpand",
    }
    for module in frame_modules:
        variable = object.__getattribute__(module, "_tf2_weight_variable")
        assert isinstance(variable, tf.Variable)
        assert variable.trainable
        assert id(variable) in tracked_ids

    interaction_blocks = [
        module for module in modules if type(module).__name__ == "SeZMInteractionBlock"
    ]
    assert interaction_blocks
    for block in interaction_blocks:
        variables = object.__getattribute__(
            block,
            "_tf2_adam_ffn_layer_scales_variables",
        )
        assert variables
        assert all(variable.trainable for variable in variables)
        assert all(id(variable) in tracked_ids for variable in variables)


def test_optional_dpa4_weights_are_tf2_trainable_variables() -> None:
    """Optional cross-grid and FFN LayerScale weights must receive gradients."""
    _assert_optional_weights_are_tracked(_make_trainable_descriptor())


@pytest.mark.parametrize("family", ["bessel", "gaussian"])
def test_fixed_basis_is_not_an_optimizer_parameter(family: str) -> None:
    """Fixed basis variables remain trackable without entering optimization."""
    descriptor = _make_trainable_descriptor(f"{family}/fix")
    restored = DescrptDPA4.deserialize(descriptor.serialize())
    for model in (descriptor, restored):
        variable = object.__getattribute__(
            model.radial_basis, "_tf2_adam_freqs_variable"
        )
        assert not model.radial_basis.trainable
        assert not variable.trainable
        assert any(candidate is variable for candidate in model.variables)
        assert all(candidate is not variable for candidate in model.trainable_variables)


def test_dpa4_deserialize_refreshes_trackable_state() -> None:
    """Serialization must preserve values and nested TensorFlow trackables."""
    descriptor = _make_trainable_descriptor()
    serialized = descriptor.serialize()

    restored = DescrptDPA4.deserialize(serialized)

    np.testing.assert_equal(restored.serialize(), serialized)
    _assert_optional_weights_are_tracked(restored)


def _make_frozen_descriptor(seed: int) -> DescrptDPA4:
    """Build a frozen descriptor whose complete state must remain trackable."""
    return DescrptDPA4(
        ntypes=2,
        sel=4,
        rcut=4.0,
        channels=4,
        n_radial=4,
        lmax=1,
        mmax=1,
        n_blocks=1,
        grid_branch=0,
        random_gamma=False,
        precision="float64",
        trainable=False,
        seed=seed,
    )


def test_frozen_descriptor_tracks_and_restores_every_parameter(tmp_path) -> None:
    """Frozen leaves are non-trainable variables included in checkpoints."""
    source = _make_frozen_descriptor(20260712)
    target = _make_frozen_descriptor(20260713)
    source_embedding = object.__getattribute__(
        source.type_embedding, "_tf2_adam_type_embedding_variable"
    )
    target_embedding = object.__getattribute__(
        target.type_embedding, "_tf2_adam_type_embedding_variable"
    )
    assert not np.array_equal(source_embedding.numpy(), target_embedding.numpy())
    assert source.variables
    assert not source.trainable_variables

    checkpoint_path = tf.train.Checkpoint(descriptor=source).save(
        str(tmp_path / "descriptor")
    )
    tf.train.Checkpoint(descriptor=target).restore(checkpoint_path).assert_consumed()

    np.testing.assert_array_equal(target_embedding.numpy(), source_embedding.numpy())


def test_promoted_parameters_release_public_tensor_shadows() -> None:
    """Variable-backed attributes must not retain their original eager tensors."""
    descriptor = _make_trainable_descriptor()
    for module in _iter_object_tree(descriptor):
        raw_attrs = object.__getattribute__(module, "__dict__")
        for name in getattr(module, "_tf2_array_variable_attrs", ()):
            assert name not in raw_attrs
        for name in getattr(module, "_tf2_array_variable_list_attrs", ()):
            assert name not in raw_attrs


def test_promoted_optional_parameter_lists_accept_none() -> None:
    """Disabled optional parameter lists retain their None sentinel."""
    descriptor = _make_trainable_descriptor()
    promoted_lists = []
    for module in _iter_object_tree(descriptor):
        for name in getattr(module, "_tf2_array_variable_list_attrs", ()):
            promoted_lists.append((module, name))

    assert promoted_lists
    for module, name in promoted_lists:
        setattr(module, name, None)
        assert getattr(module, name) is None
        storage_name = module._tf2_array_variable_list_storage_name(name)
        assert object.__getattribute__(module, storage_name) is None
        assert name not in object.__getattribute__(module, "__dict__")


def test_random_gamma_supports_train_and_eval_tracing_modes() -> None:
    """Default DPA4 configs keep augmentation train-only in TF2."""
    descriptor = DescrptDPA4(
        ntypes=2,
        sel=4,
        rcut=4.0,
        channels=4,
        n_radial=4,
        lmax=1,
        mmax=1,
        n_blocks=1,
        precision="float64",
        random_gamma=True,
        seed=20260712,
    )

    assert descriptor._in_training_mode() is False
    descriptor.set_training_mode(True)
    assert descriptor._in_training_mode() is True
    restored = DescrptDPA4.deserialize(descriptor.serialize())
    assert restored.random_gamma is True
    assert restored._in_training_mode() is False


def test_random_gamma_rng_advances_inside_tf_function() -> None:
    """TensorFlow random draws must happen at execution, not trace, time."""
    like = xp.ones((16,), dtype=xp.float64)

    @tf.function
    def draw_gamma():
        return xp_uniform(like, 16, 0.0, 2.0 * np.pi).unwrap()

    first = draw_gamma().numpy()
    second = draw_gamma().numpy()

    assert not np.array_equal(first, second)


def test_dynamic_radial_mixer_accepts_unknown_rank_tensor_specs() -> None:
    """Runtime rank and shape checks support fully unknown TensorSpecs."""
    mixer = DynamicRadialDegreeMixer(
        lmax=1,
        mmax=1,
        channels=4,
        mode="degree_channel",
        rank=0,
        precision="float64",
        seed=20260712,
        trainable=True,
    )

    @tf.function(
        input_signature=(
            tf.TensorSpec(shape=None, dtype=tf.float64),
            tf.TensorSpec(shape=None, dtype=tf.float64),
        )
    )
    def apply_mixer(x_local: tf.Tensor, radial_feat: tf.Tensor) -> tf.Tensor:
        return to_tf_tensor(mixer(wrap_tensor(x_local), wrap_tensor(radial_feat)))

    for nedge in (2, 3):
        inputs = tf.ones((nedge, mixer.reduced_dim, mixer.channels), tf.float64)
        output = apply_mixer(inputs, inputs)
        assert tuple(output.shape) == (nedge, mixer.reduced_dim, mixer.channels)


def _make_edge_descriptor() -> DescrptDPA4:
    """Build the smallest descriptor that still runs one interaction block."""
    return DescrptDPA4(
        ntypes=2,
        sel=4,
        rcut=4.0,
        channels=4,
        n_radial=4,
        lmax=1,
        mmax=1,
        n_blocks=1,
        grid_branch=0,
        random_gamma=False,
        precision="float64",
        trainable=True,
        seed=20260725,
    )


def test_call_graph_supports_an_empty_edge_list() -> None:
    """A graph whose atom has no neighbors must reduce without scattering."""
    descriptor = _make_edge_descriptor()

    def run(n_node, atype, edge_index, edge_vec, edge_mask):
        graph = NeighborGraph(
            n_node=wrap_tensor(n_node),
            edge_index=wrap_tensor(edge_index),
            edge_vec=wrap_tensor(edge_vec),
            edge_mask=wrap_tensor(edge_mask),
        )
        descrpt = descriptor.call_graph(graph, wrap_tensor(atype)).invariant
        return to_tf_tensor(descrpt)

    args = (
        to_tf_tensor(np.ones((1,), dtype=np.int64)),
        to_tf_tensor(np.zeros((1,), dtype=np.int64)),
        to_tf_tensor(np.zeros((2, 0), dtype=np.int64)),
        to_tf_tensor(np.zeros((0, 3), dtype=np.float64)),
        to_tf_tensor(np.zeros((0,), dtype=bool)),
    )
    eager_descrpt = run(*args)
    assert tuple(eager_descrpt.shape) == (1, descriptor.channels)
    assert np.all(np.isfinite(eager_descrpt.numpy()))

    traced_descrpt = tf.function(run, reduce_retracing=True)(*args)
    np.testing.assert_allclose(traced_descrpt.numpy(), eager_descrpt.numpy())


def test_call_supports_a_zero_width_neighbor_list() -> None:
    """The dense path must survive a neighbor list with no neighbor slots."""
    descriptor = _make_edge_descriptor()
    coord_ext = to_tf_tensor(np.zeros((1, 1, 3), dtype=np.float64))
    atype_ext = to_tf_tensor(np.zeros((1, 1), dtype=np.int64))
    nlist = to_tf_tensor(np.zeros((1, 1, 0), dtype=np.int64))

    def run(coord, atype, neighbors):
        return to_tf_tensor(
            descriptor(wrap_tensor(coord), wrap_tensor(atype), wrap_tensor(neighbors))[
                0
            ]
        )

    eager = run(coord_ext, atype_ext, nlist)
    assert tuple(eager.shape) == (1, 1, descriptor.channels)
    assert np.all(np.isfinite(eager.numpy()))

    traced = tf.function(run, reduce_retracing=True)(coord_ext, atype_ext, nlist)
    np.testing.assert_allclose(traced.numpy(), eager.numpy())
