# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element priors for DPA4."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
)
from deepmd.checkpoint.definition import (
    restore_definition,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    EnvironmentInitialEmbedding,
)
from deepmd.dpmodel.descriptor.type_tables import (
    ElementPrior,
    SeZMTypeEmbedding,
)
from deepmd.dpmodel.elements import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.elements.prior import (
    element_prior,
)
from deepmd.dpmodel.tasks import (
    TaskModels,
)
from deepmd.execution.kernels.dpa4.selection import (
    prepare_cuda_freeze,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)

from .....cases.models.dpa4 import (
    jitter_zero_arrays,
)
from .....cases.models.dpa4_descriptor import (
    descriptor_cluster,
    preset_descriptor_options,
)
from ....support.dpa4_kernels import portable_baseline  # noqa: F401

if TYPE_CHECKING:
    from pathlib import (
        Path,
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


@pytest.mark.parametrize(
    ("preset", "pair_prior"),
    [("dpa4.5-nano", False), ("dpa4c-mini", False), ("dpa4c-mini", True)],
)
def test_pretrained_element_subset(
    preset: str, pair_prior: bool, tmp_path: Path
) -> None:
    """Reordering a subset preserves learned priors, pair tables and derivatives."""
    options = {
        "precision": "float64",
        "contact_clamp": 0.75,
        "seed": 17,
    }
    if preset == "dpa4.5-nano":
        options.update(sel=12, random_gamma=False, use_element_prior=True)
    symbols = ["La", "O", "Ac", "H"]
    state = {}
    if pair_prior:
        # The checkpoint determines the input width of the ordered-pair network.
        table = element_prior(symbols, padding=True)[0]
        # Distinguish checkpoint rows from a regenerated periodic table.
        table[:-1] += np.arange(1, len(symbols) + 1)[:, None] / 8.0
        state["atomic_model.descriptor.pair_film.periodic_prior"] = torch.as_tensor(
            table
        )
    params = {
        "preset": f"{preset}-v20261111",
        "type_map": symbols,
        "descriptor": options,
        "fitting_net": {"precision": "float64", "seed": 17},
        "preset_out_bias": {"energy": [-1.0, 2.0, 3.0, 0.0]},
        "pair_exclude_types": [[0, 3], [1, 2]],
    }
    model = build(restore_definition(params, state, prefix="")).cpu().eval()
    source = model.get_descriptor()
    source.reinit_exclude([(0, 3), (1, 2)])
    rows = [2, 3, 0]
    padded = [*rows, 4]
    # A checkpoint can contain different constants from the installed tables.
    expected = {}
    for name, value in source.state_dict().items():
        if name.endswith("prior_features"):
            value.add_(0.25)
            expected[name] = value[rows]
        elif name.endswith(("prior_mean", "prior_scale")):
            value.add_(0.5)
            expected[name] = value.clone()
        elif name.endswith(("adamw_element_prior", "env_seed_embedding.output_proj.w")):
            value.fill_(0.01)
    if preset == "dpa4.5-nano":
        assert expected.keys() == {
            f"{stream}.element_prior.{field}"
            for stream in ("type_embedding", "env_seed_embedding.env_type_embed")
            for field in ("prior_features", "prior_mean", "prior_scale")
        }
        expected["env_seed_embedding.env_type_embed.adam_type_embedding"] = (
            source.env_seed_embedding.env_type_embed.adam_type_embedding[padded]
        )
    elif pair_prior:
        torch.testing.assert_close(
            source.pair_film.periodic_prior, torch.as_tensor(table), rtol=0, atol=0
        )
        expected["pair_film.periodic_prior"] = torch.as_tensor(table[padded])
    else:
        assert source.pair_film.periodic_prior is None
    expected["type_embedding.adam_type_embedding"] = (
        source.type_embedding.adam_type_embedding[padded]
    )
    clamp = source.contact_clamp
    clamp.edges[:-1, :-1].mul_(0.9)
    clamp.contacts[:-1, :-1, 0].copy_(clamp.edges[:-1, :-1])
    expected["contact_clamp.edges"] = clamp.edges[padded][:, padded]
    expected["contact_clamp.contacts"] = clamp.contacts[padded][:, padded]

    restored = type(model).deserialize(model.serialize()).cpu().eval()
    # The selected task must recover the recorded prior before binding its weights.
    path = tmp_path / "elements.pt"
    checkpoint.write(
        path, TaskModels({"elements": restored}, {"model_dict": {"elements": params}})
    )
    saved = checkpoint.read(path).restore("elements").state_dict()
    # A loaded mask determines both type selection and the next portable record.
    restored.atomic_model.reinit_pair_exclude([(1, 2)])
    restored.get_descriptor().reinit_exclude([])
    restored.load_state_dict(saved)
    restored.change_type_map(["Ac", "H", "La"])
    assert restored.atomic_model.pair_exclude_types == [(2, 1)]
    target = restored.get_descriptor()
    assert target.exclude_types == [(2, 1)]
    state = target.state_dict()
    for name, value in expected.items():
        torch.testing.assert_close(state[name], value, rtol=0, atol=0)
    assert not target.type_embedding(None)[-1].count_nonzero()

    coord = torch.tensor(descriptor_cluster(41, 5, 8, 6.0)[0].reshape(1, 5, 3))
    types = torch.tensor([[2, 1, 0, 1, 0]])
    reference = forward_graph(
        model, coord, torch.tensor(rows)[types], do_atomic_virial=True
    )
    actual = forward_graph(restored, coord, types, do_atomic_virial=True)
    for key in ("atom_energy", "energy", "force", "virial", "atom_virial"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-12, atol=1e-12)
    restored.train()
    forward_graph(restored, coord, types)["force"].square().sum().backward()
    assert target.type_embedding.adam_type_embedding.grad.abs().max() > 0
    if preset == "dpa4.5-nano":
        env = target.env_seed_embedding.env_type_embed
        assert env.adam_type_embedding.grad.abs().max() > 0
    with pytest.raises(ValueError, match="new elements"):
        target.change_type_map(["Ac", "H", "La", "Fe"])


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
