# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4.network.embedding import (
    EnvironmentInitialEmbedding,
)
from deepmd.dpmodel.descriptor.embedding.type_tables import (
    ElementPrior,
    SeZMTypeEmbedding,
)
from deepmd.execution.kernels.dpa4.selection import (
    prepare_cuda_freeze,
)
from tests.cases.data.cluster import (
    descriptor_cluster,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
    preset_descriptor_options,
)

pytestmark = pytest.mark.usefixtures("portable_baseline")


_PERIODIC_TYPE_MAP = list(PERIODIC_TABLE)


def _embedding(embed_dim: int, prior: ElementPrior | None) -> SeZMTypeEmbedding:
    """A small float32 type embedding with the given prior."""
    return SeZMTypeEmbedding(
        ntypes=len(_PERIODIC_TYPE_MAP),
        embed_dim=embed_dim,
        precision="float32",
        seed=3,
        element_prior=prior,
    ).cpu()


def _prior(embed_dim: int) -> ElementPrior:
    return ElementPrior(
        type_map=_PERIODIC_TYPE_MAP,
        ntypes=len(_PERIODIC_TYPE_MAP),
        embed_dim=embed_dim,
        precision="float32",
    ).cpu()


def _trained_prior(embed_dim: int, seed: int) -> ElementPrior:
    """A prior whose projection is far from zero, so the fold is observable."""
    prior = _prior(embed_dim)
    with torch.no_grad():
        prior.adamw_element_prior.normal_(
            std=0.4, generator=torch.Generator().manual_seed(seed)
        )
    return prior


def test_zero_init_embedding_is_bitwise_identical() -> None:
    """A zero projection leaves the plain embedding untouched, bit for bit."""
    plain = _embedding(8, None)
    armed = _embedding(8, _prior(8))
    index = torch.tensor(
        [0, 5, 26, len(_PERIODIC_TYPE_MAP) - 1, len(_PERIODIC_TYPE_MAP)]
    )
    assert not armed.element_prior().any()
    assert torch.equal(armed(index), plain(index))
    assert torch.equal(armed(None), plain(None))


def test_fold_matches_the_unfolded_gather() -> None:
    """The folded table reproduces every gathered row exactly."""
    armed = _embedding(8, _trained_prior(8, seed=7)).eval()
    index = torch.tensor(
        [0, 5, 26, len(_PERIODIC_TYPE_MAP) - 1, len(_PERIODIC_TYPE_MAP)]
    )
    expected = armed(index).clone()
    expected_table = armed(None).clone()
    armed.fold_element_prior()
    assert torch.equal(armed(index), expected)
    assert torch.equal(armed(None), expected_table)
    assert armed._folded_table is not None


def test_environment_embedding_carries_the_prior() -> None:
    """The edge type embedding of the env seed round-trips its prior."""
    options = {
        "ntypes": len(_PERIODIC_TYPE_MAP),
        "n_radial": 4,
        "channels": 8,
        "embed_dim": 8,
        "axis_dim": 4,
        "type_dim": 4,
        "hidden_dim": 8,
        "precision": "float32",
    }
    embedding = EnvironmentInitialEmbedding(
        **options, element_prior=_trained_prior(4, seed=13)
    ).cpu()
    data = embedding.serialize()
    assert data["config"]["element_prior"] is not None
    restored = EnvironmentInitialEmbedding.deserialize(data).cpu()
    assert torch.equal(
        restored.env_type_embed.element_prior.adamw_element_prior,
        embedding.env_type_embed.element_prior.adamw_element_prior,
    )
    data["@variables"] = {
        key: value
        for key, value in data["@variables"].items()
        if not key.startswith("env_type_embed.element_prior.")
    }
    with pytest.raises(ValueError, match="prior_features"):
        EnvironmentInitialEmbedding.deserialize(data)

    plain = EnvironmentInitialEmbedding(**options)
    assert plain.serialize()["config"]["element_prior"] is None


@pytest.fixture
def prior_options() -> dict:
    """Small clusters with node and environment tables."""
    return preset_descriptor_options(
        "dpa4.5-nano-v20261111",
        ntypes=2,
        type_map=["O", "H"],
        sel=[12],
        rcut=4.0,
        precision="float64",
        seed=29,
        use_element_prior=True,
    )


def _output_and_gradient(
    descriptor: DescrptDPA4, inputs: tuple[np.ndarray, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate the squared output norm with respect to coordinates and weights."""
    coord, atype, nlist = inputs
    coord = torch.tensor(coord, dtype=torch.float64, requires_grad=True)
    atype = torch.tensor(atype, dtype=torch.int64)
    nlist = torch.tensor(nlist, dtype=torch.int64)
    output = descriptor(coord, atype, nlist)[0]
    output.square().sum().backward()
    return output.detach(), coord.grad


def _embeddings(descriptor: DescrptDPA4) -> list[SeZMTypeEmbedding]:
    """Each feature stream uses its own learnable element prior."""
    embeddings = [
        descriptor.type_embedding,
        descriptor.env_seed_embedding.env_type_embed,
    ]
    assert sum(isinstance(m, ElementPrior) for m in descriptor.modules()) == len(
        embeddings
    )
    return embeddings


def _randomized_descriptor(options: dict, seed: int) -> dict:
    """Serialize the descriptor and perturb its zero-initialized response parameters."""
    data = DescrptDPA4(**options).serialize()
    return jitter_zero_arrays(data, np.random.default_rng(seed))


def test_descriptor_zero_init_is_bitwise_identical(prior_options: dict) -> None:
    """The whole descriptor is unchanged by a zero projection."""
    armed = DescrptDPA4(**prior_options).to("cpu").eval()
    options = {**prior_options, "use_element_prior": False}
    plain = (
        DescrptDPA4.deserialize(_randomized_descriptor(options, seed=43)).cpu().eval()
    )
    missing, unexpected = armed.load_state_dict(plain.state_dict(), strict=False)
    assert missing and all(".element_prior." in name for name in missing)
    assert not unexpected
    inputs = descriptor_cluster(41, 10, 12, 4.0)
    for embedding in _embeddings(armed):
        assert torch.count_nonzero(embedding.element_prior()) == 0
    output, gradient = _output_and_gradient(armed, inputs)
    expected_output, expected_gradient = _output_and_gradient(plain, inputs)
    assert expected_gradient.abs().max() > 1e-9
    assert torch.equal(output, expected_output)
    assert torch.equal(gradient, expected_gradient)


def test_fold_matches_the_unfolded_descriptor(prior_options: dict) -> None:
    """All projections learn through the live tables and fold without numerical drift."""
    data = _randomized_descriptor(prior_options, seed=43)
    reference = DescrptDPA4.deserialize(data).to("cpu").eval()
    folded = DescrptDPA4.deserialize(data).to("cpu").eval()
    inputs = descriptor_cluster(47, 10, 12, 4.0)
    expected_output, expected_gradient = _output_and_gradient(reference, inputs)
    assert expected_gradient.abs().max() > 1e-9
    for embedding in _embeddings(folded):
        assert torch.count_nonzero(embedding.element_prior()) > 0
        embedding.fold_element_prior()
        assert embedding._folded_table is not None
    output, gradient = _output_and_gradient(folded, inputs)
    assert torch.equal(output, expected_output)
    assert torch.equal(gradient, expected_gradient)

    # The live table is E + F @ W for real elements. Padding has no features.
    projections = {}
    for embedding in _embeddings(reference):
        prior = embedding.element_prior
        weight = prior.adamw_element_prior
        assert weight.requires_grad
        table_grad = embedding.adam_type_embedding.grad[: prior.ntypes]
        expected = prior.prior_features.T @ table_grad
        assert torch.count_nonzero(expected) > 0
        torch.testing.assert_close(weight.grad, expected, rtol=1e-12, atol=1e-14)
        projections[weight] = weight.detach().clone()
    torch.optim.AdamW(reference.parameters(), weight_decay=0.0).step()
    for weight, initial in projections.items():
        assert not torch.equal(weight, initial)


def test_prepare_cuda_freeze_folds_every_prior(prior_options: dict) -> None:
    """The freeze preparation of the descriptor folds every active table."""
    data = _randomized_descriptor(prior_options, seed=53)
    descriptor = DescrptDPA4.deserialize(data).to("cpu")
    descriptor.eval()
    prepare_cuda_freeze(descriptor)
    embeddings = _embeddings(descriptor)
    assert all(embedding._folded_table is not None for embedding in embeddings)
    descriptor.float()
    assert all(
        embedding._folded_table.dtype == torch.float32 for embedding in embeddings
    )
    descriptor.train()
    with torch.no_grad():
        for embedding in embeddings:
            assert embedding._folded_table is None
            embedding.adam_type_embedding.add_(0.25)
    descriptor.eval()
    for embedding in embeddings:
        expected = embedding.adam_type_embedding + embedding.element_prior()
        torch.testing.assert_close(embedding(None), expected, rtol=0, atol=0)
