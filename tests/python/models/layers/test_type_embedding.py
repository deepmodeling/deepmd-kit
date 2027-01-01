# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type order, learned embeddings and electronic configuration inputs."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.nn.type_embed import (
    TypeEmbedNet,
)
from deepmd.execution.bindings.factory import (
    get_model,
)

from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize("precision", ["float64", "bfloat16"])
def test_electronic_embedding_state(precision: str) -> None:
    """The electronic table follows model placement but remains a fixed input."""
    embedding = TypeEmbedNet(
        ntypes=2,
        neuron=[4, 4],
        precision=precision,
        use_econf_tebd=True,
        use_tebd_bias=True,
        resnet_dt=True,
        padding=True,
        type_map=["O", "H"],
        seed=GLOBAL_SEED,
    )
    expected = embedding()
    assert expected.dtype == getattr(torch, precision)
    assert expected.shape == (3, 4)
    torch.testing.assert_close(expected[-1], torch.zeros_like(expected[-1]))
    assert dict(embedding.named_buffers())["econf_tebd"] is embedding.econf_tebd
    for gradient in torch.autograd.grad(expected.sum(), tuple(embedding.parameters())):
        assert torch.isfinite(gradient).all()
    embedding.change_type_map(["H", "O"])
    torch.testing.assert_close(embedding(), expected[[1, 0, 2]])

    # The serialized configuration retains the construction precision after a cast.
    embedding.to(dtype=torch.float32 if precision == "float64" else torch.float64)
    cast = embedding()
    restored = TypeEmbedNet.deserialize(embedding.serialize())
    torch.testing.assert_close(restored(), cast)
    restored.change_type_map(["O", "H"])
    torch.testing.assert_close(restored(), cast[[1, 0, 2]])


@pytest.mark.parametrize(
    ("old_size", "new_size", "hidden", "activation", "electronic", "resnet_dt"),
    [
        # A one-hot input adds a residual when the layer width is N or 2N.
        (4, 4, [4], "linear", False, False),
        (2, 2, [4], "linear", False, True),
        (2, 4, [4, 8], "linear", False, False),
        (4, 2, [4], "linear", False, False),
        (3, 4, [4], "linear", False, True),
        (4, 3, [4, 8], "linear", False, True),
        (3, 5, [4, 8], "tanh", False, False),
        # Electronic input width is independent of the type count.
        (3, 3, [4], "tanh", True, False),
        (2, 4, [4, 8], "tanh", True, False),
        (4, 2, [4], "linear", True, False),
    ],
)
def test_change_type_map(
    old_size: int,
    new_size: int,
    hidden: list[int],
    activation: str,
    electronic: bool,
    resnet_dt: bool,
) -> None:
    """All retained elements keep their embeddings through a type-map change."""
    elements = ["O", "H", "C", "N", "Fe"]
    initial = elements[:old_size]
    updated = elements[:new_size][::-1]
    model = TypeEmbedNet(
        ntypes=old_size,
        type_map=initial,
        neuron=hidden,
        activation_function=activation,
        resnet_dt=resnet_dt,
        use_tebd_bias=True,
        use_econf_tebd=electronic,
        seed=GLOBAL_SEED,
    )
    expected = model()
    width = model.serialize()["embedding"]["in_dim"] if electronic else new_size
    model.change_type_map(updated)
    assert model.serialize()["embedding"]["in_dim"] == width
    actual = model()
    if not electronic:
        has_step = resnet_dt and hidden[0] in (new_size, 2 * new_size)
        assert (model.embedding_net[0].idt is not None) == has_step
    assert actual.shape == (new_size, hidden[-1])
    for index, element in enumerate(initial):
        if element in updated:
            torch.testing.assert_close(actual[updated.index(element)], expected[index])


def test_zero_timestep_preserves_the_original_type_map() -> None:
    """A zero residual scale cannot absorb a change of one-hot skip rows."""
    model = TypeEmbedNet(
        ntypes=2,
        type_map=["O", "H"],
        neuron=[4],
        activation_function="linear",
        resnet_dt=True,
        seed=GLOBAL_SEED,
    )
    with torch.no_grad():
        model.embedding_net[0].idt[0] = 0.0
    original = deepcopy(model.serialize())
    with pytest.raises(ValueError, match="zero timestep"):
        model.change_type_map(["H", "O"])
    np.testing.assert_equal(model.serialize(), original)


def test_type_extension_follows_initialization_seed() -> None:
    def extend(seed: int) -> torch.Tensor:
        model = TypeEmbedNet(ntypes=2, type_map=["O", "H"], neuron=[7], seed=seed)
        model = TypeEmbedNet.deserialize(model.serialize())
        model.change_type_map(["O", "H", "C"])
        return model.embedding_net[0].w[2]

    torch.testing.assert_close(extend(17), extend(17), rtol=0, atol=0)
    assert not torch.equal(extend(17), extend(18))


def test_element_tables_keep_their_learned_projections() -> None:
    """Node and edge tables have distinct projections of the same fixed inputs."""
    definition = dpa4_model_config()
    definition["descriptor"].update(use_env_seed=True, use_element_prior=True)
    model = get_model(definition)
    descriptor = model.get_descriptor()
    node = descriptor.type_embedding
    edge = descriptor.env_seed_embedding.env_type_embed
    with torch.no_grad():
        node.element_prior.adamw_element_prior.fill_(0.5)
    tables = model.type_embeddings()
    assert set(tables) == {"descriptor", "descriptor.env_seed_embedding"}
    for name, layer in (("descriptor", node), ("descriptor.env_seed_embedding", edge)):
        table = tables[name]
        assert table.type_map == ("O", "H")
        assert table.padding_row == 2
        prior = layer.element_prior
        torch.testing.assert_close(table.prior, prior.prior_features)
        expected = (
            layer.adam_type_embedding[:-1] + table.prior @ prior.adamw_element_prior
        )
        torch.testing.assert_close(table.values[:-1], expected)
        torch.testing.assert_close(table.values[2], layer.adam_type_embedding[2])
    with torch.no_grad():
        node.adam_type_embedding[1].add_(1.0)
    current = model.type_embeddings()
    torch.testing.assert_close(
        current["descriptor"].values[1], tables["descriptor"].values[1] + 1.0
    )
    torch.testing.assert_close(
        current["descriptor.env_seed_embedding"].values,
        tables["descriptor.env_seed_embedding"].values,
    )
