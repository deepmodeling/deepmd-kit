# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element priors and degree-balanced normalization for DPA4."""

from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    ElementPrior,
    EnvironmentInitialEmbedding,
    SeZMTypeEmbedding,
)
from deepmd.dpmodel.descriptor.dpa4_nn.norm import (
    EquivariantRMSNorm,
)
from deepmd.dpmodel.elements import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.elements.configuration import (
    subshell_occupations,
)
from deepmd.dpmodel.elements.prior import (
    ELEMENT_PRIOR_FEATURES,
    element_descriptors,
    element_prior,
    standardize_descriptors,
    valence_occupations,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)

from .....cases.models.dpa4 import (
    jitter_zero_arrays,
)
from .....cases.models.dpa4_descriptor import (
    descriptor_cluster,
    preset_descriptor_options,
)

# === Element prior ===

GATES = (
    "DP_TRITON_INFER",
    "DP_CUDA_INFER",
    "DP_CUTILE_INFER",
    "DP_CUTE_INFER",
    "DP_TRITON_TRAIN",
    "DP_CUDA_TRAIN",
)
_PERIODIC_TYPE_MAP = list(PERIODIC_TABLE)


@pytest.fixture(autouse=True)
def quiet_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the reference kernels off so the comparison is device independent."""
    for name in GATES:
        monkeypatch.setenv(name, "0")


def _embedding(embed_dim: int, prior: ElementPrior | None) -> SeZMTypeEmbedding:
    """A small float32 type embedding with the given prior."""
    return SeZMTypeEmbedding(
        ntypes=len(_PERIODIC_TYPE_MAP),
        embed_dim=embed_dim,
        precision="float32",
        seed=3,
        element_prior=prior,
    )


def _prior(embed_dim: int) -> ElementPrior:
    return ElementPrior(
        type_map=_PERIODIC_TYPE_MAP,
        ntypes=len(_PERIODIC_TYPE_MAP),
        embed_dim=embed_dim,
        precision="float32",
    )


def _trained_prior(embed_dim: int, seed: int) -> ElementPrior:
    """A prior whose projection is far from zero, so the fold is observable."""
    prior = _prior(embed_dim)
    prior.adamw_element_prior = (
        np.random.default_rng(seed)
        .normal(scale=0.4, size=(len(ELEMENT_PRIOR_FEATURES), embed_dim))
        .astype(np.float32)
    )
    return prior


def test_descriptors_match_the_periodic_table() -> None:
    """Period, group, radius and valence counts of known elements."""
    descriptors = element_descriptors(_PERIODIC_TYPE_MAP)
    assert descriptors.shape == (len(_PERIODIC_TYPE_MAP), len(ELEMENT_PRIOR_FEATURES))
    # ``log Z`` is the fourth descriptor; the valence counts follow it.
    expected = {
        "H": (1, 1, 1, 0, 0, 0),
        "C": (2, 14, 2, 2, 0, 0),
        "Fe": (4, 8, 2, 0, 6, 0),
        "Pd": (5, 10, 0, 0, 10, 0),
        "La": (6, 3, 2, 0, 1, 0),
        "Ce": (6, 3, 2, 0, 1, 1),
        "Au": (6, 11, 1, 0, 10, 14),
        "Og": (7, 18, 2, 6, 10, 14),
    }
    for first, last in (("La", "Lu"), ("Ac", "Lr")):
        start = _PERIODIC_TYPE_MAP.index(first)
        stop = _PERIODIC_TYPE_MAP.index(last) + 1
        np.testing.assert_array_equal(descriptors[start:stop, 1], 3)
    for element, values in expected.items():
        row = descriptors[_PERIODIC_TYPE_MAP.index(element)]
        assert tuple(int(x) for x in row[0:2]) == values[0:2]
        assert tuple(int(x) for x in row[4:]) == tuple(values[2:])
    # The covalent radius column reads the table the descriptor already uses.
    from deepmd.dpmodel.elements.radii import (
        COVALENT_RADII,
    )

    for element in ("H", "C", "Fe", "Au"):
        z = _PERIODIC_TYPE_MAP.index(element) + 1
        assert descriptors[z - 1][2] == pytest.approx(COVALENT_RADII[z - 1])


def test_valence_counts_recover_the_atomic_number() -> None:
    """Every ground-state configuration sums to its own electron count."""
    for element in _PERIODIC_TYPE_MAP:
        occupations = subshell_occupations(element)
        assert sum(occupations.values()) == _PERIODIC_TYPE_MAP.index(element) + 1
        s, p, d, f = valence_occupations(element)
        assert min(s, p, d, f) >= 0


def test_standardization_is_exact() -> None:
    """The standardized descriptors are centered and scaled column by column."""
    standardized, mean, scale = standardize_descriptors(
        element_descriptors(_PERIODIC_TYPE_MAP)
    )
    np.testing.assert_allclose(standardized.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(standardized.std(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        standardized * scale + mean, element_descriptors(_PERIODIC_TYPE_MAP), atol=1e-12
    )
    symbols = ["U", "H", "Ce"]
    selected, mu, sigma = element_prior(symbols, padding=True)
    np.testing.assert_array_equal(
        selected[:-1], standardized[[_PERIODIC_TYPE_MAP.index(s) for s in symbols]]
    )
    np.testing.assert_array_equal(selected[-1], 0)
    np.testing.assert_array_equal(mu, mean)
    np.testing.assert_array_equal(sigma, scale)
    # A column without spread keeps unit scale instead of dividing by zero.
    constant, _, unit = standardize_descriptors(
        np.ones((4, len(ELEMENT_PRIOR_FEATURES)))
    )
    assert np.all(unit == 1.0)
    assert np.all(constant == 0.0)


def test_zero_init_embedding_is_bitwise_identical() -> None:
    """A zero projection leaves the plain embedding untouched, bit for bit."""
    plain = _embedding(8, None)
    armed = _embedding(8, _prior(8))
    armed.adam_type_embedding = plain.adam_type_embedding.copy()
    index = np.array([0, 5, 26, len(_PERIODIC_TYPE_MAP) - 1, len(_PERIODIC_TYPE_MAP)])
    assert not np.any(armed.element_prior())
    np.testing.assert_array_equal(armed(index), plain(index))
    np.testing.assert_array_equal(armed(None), plain(None))


def test_fold_matches_the_unfolded_gather() -> None:
    """The folded table reproduces every gathered row exactly."""
    armed = _embedding(8, _trained_prior(8, seed=7))
    index = np.array([0, 5, 26, len(_PERIODIC_TYPE_MAP) - 1, len(_PERIODIC_TYPE_MAP)])
    expected = armed(index).copy()
    expected_table = armed(None).copy()
    armed.fold_element_prior()
    np.testing.assert_array_equal(armed(index), expected)
    np.testing.assert_array_equal(armed(None), expected_table)
    assert armed._folded_table is not None


def test_environment_embedding_carries_the_prior() -> None:
    """The edge type embedding of the env seed round-trips its prior."""
    embedding = EnvironmentInitialEmbedding(
        ntypes=len(_PERIODIC_TYPE_MAP),
        n_radial=4,
        channels=8,
        embed_dim=8,
        axis_dim=4,
        type_dim=4,
        hidden_dim=8,
        precision="float32",
        element_prior=_trained_prior(4, seed=13),
    )
    data = embedding.serialize()
    assert data["config"]["element_prior"] is not None
    restored = EnvironmentInitialEmbedding.deserialize(data)
    np.testing.assert_array_equal(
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

    plain = EnvironmentInitialEmbedding(
        ntypes=len(_PERIODIC_TYPE_MAP),
        n_radial=4,
        channels=8,
        embed_dim=8,
        axis_dim=4,
        type_dim=4,
        hidden_dim=8,
        precision="float32",
    )
    assert plain.serialize()["config"]["element_prior"] is None


@pytest.fixture(params=["dpa4.5-nano-v20261111"])
def prior_options(request: pytest.FixtureRequest) -> dict:
    """Small clusters with node and environment tables."""
    return preset_descriptor_options(
        request.param,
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
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the squared output norm with respect to coordinates and weights."""
    coord, atype, nlist = inputs
    coord = torch.tensor(coord, dtype=torch.float64, requires_grad=True)
    atype = torch.tensor(atype, dtype=torch.int64)
    nlist = torch.tensor(nlist, dtype=torch.int64)
    output = descriptor(coord, atype, nlist)[0]
    output.square().sum().backward()
    return output.detach().numpy(), coord.grad.numpy()


@pytest.mark.parametrize("preset", ["dpa4.5-nano", "dpa4c-mini"])
def test_pretrained_element_subset(preset: str) -> None:
    """Reordering a subset preserves learned priors, pair tables and derivatives."""
    options = {
        "precision": "float64",
        "contact_clamp": 0.75,
        "use_amp": False,
        "seed": 17,
    }
    if preset == "dpa4.5-nano":
        options.update(sel=12, random_gamma=False, use_element_prior=True)
    model = (
        get_model(
            {
                "preset": f"{preset}-v20261111",
                "type_map": ["La", "O", "Ac", "H"],
                "descriptor": options,
                "fitting_net": {"precision": "float64", "seed": 17},
                "preset_out_bias": {"energy": [-1.0, 2.0, 3.0, 0.0]},
                "pair_exclude_types": [[0, 3], [1, 2]],
            }
        )
        .cpu()
        .eval()
    )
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
        elif name.endswith("adamw_element_prior"):
            value.fill_(0.01)
    if preset == "dpa4.5-nano":
        assert "type_embedding.element_prior.prior_features" in expected
    expected["type_embedding.adam_type_embedding"] = (
        source.type_embedding.adam_type_embedding[padded]
    )
    clamp = source.contact_clamp
    clamp.edges[:-1, :-1].mul_(0.9)
    clamp.contacts[:-1, :-1, 0].copy_(clamp.edges[:-1, :-1])
    expected["contact_clamp.edges"] = clamp.edges[padded][:, padded]
    expected["contact_clamp.contacts"] = clamp.contacts[padded][:, padded]

    restored = type(model).deserialize(model.serialize()).cpu().eval()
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
    reference = model(coord, torch.tensor(rows)[types], do_atomic_virial=True)
    actual = restored(coord, types, do_atomic_virial=True)
    for key in ("atom_energy", "energy", "force", "virial", "atom_virial"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-12, atol=1e-12)
    restored.train()
    restored(coord, types)["force"].square().sum().backward()
    assert target.type_embedding.adam_type_embedding.grad.abs().max() > 0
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
    """Serialize the descriptor and populate every zero-initialized table."""
    data = DescrptDPA4(**options).serialize()
    return jitter_zero_arrays(data, np.random.default_rng(seed))


def test_descriptor_zero_init_is_bitwise_identical(prior_options: dict) -> None:
    """The whole descriptor is unchanged by a zero projection."""
    armed = DescrptDPA4(**prior_options).to("cpu").eval()
    options = {**prior_options, "use_element_prior": False}
    plain = DescrptDPA4(**options).to("cpu").eval()
    inputs = descriptor_cluster(41, 10, 12, 4.0)
    for embedding in _embeddings(armed):
        assert torch.count_nonzero(embedding.element_prior()) == 0
    output, gradient = _output_and_gradient(armed, inputs)
    expected_output, expected_gradient = _output_and_gradient(plain, inputs)
    np.testing.assert_array_equal(output, expected_output)
    np.testing.assert_array_equal(gradient, expected_gradient)


def test_fold_matches_the_unfolded_descriptor(prior_options: dict) -> None:
    """All projections learn through the live tables and fold without numerical drift."""
    data = _randomized_descriptor(prior_options, seed=43)
    reference = DescrptDPA4.deserialize(data).to("cpu").eval()
    folded = DescrptDPA4.deserialize(data).to("cpu").eval()
    inputs = descriptor_cluster(47, 10, 12, 4.0)
    expected_output, expected_gradient = _output_and_gradient(reference, inputs)
    assert np.abs(expected_gradient).max() > 1e-9
    for embedding in _embeddings(folded):
        assert torch.count_nonzero(embedding.element_prior()) > 0
        embedding.fold_element_prior()
        assert embedding._folded_table is not None
    output, gradient = _output_and_gradient(folded, inputs)
    np.testing.assert_array_equal(output, expected_output)
    np.testing.assert_array_equal(gradient, expected_gradient)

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
    descriptor.prepare_cuda_freeze()
    for embedding in _embeddings(descriptor):
        assert embedding._folded_table is not None
    # Folded buffer tracks module dtype changes and invalidates on return to train().
    descriptor.float()
    assert descriptor.type_embedding._folded_table.dtype == torch.float32
    descriptor.train()
    assert descriptor.type_embedding._folded_table is None
    with torch.no_grad():
        descriptor.type_embedding.adam_type_embedding.add_(0.25)
    descriptor.eval()
    expected = (
        descriptor.type_embedding.adam_type_embedding
        + descriptor.type_embedding.element_prior()
    )
    torch.testing.assert_close(
        descriptor.type_embedding(None), expected, rtol=0, atol=0
    )


# === Degree-balanced normalization ===


def reference_norm(norm: EquivariantRMSNorm, x: np.ndarray) -> np.ndarray:
    """Evaluate the equivariant RMSNorm from its definition, degree by degree."""
    lmax = norm.lmax
    row = x[:, 0, 0, :]
    mean = row.mean(axis=-1, keepdims=True)
    centered = row - mean
    # Every degree contributes the mean square of its coefficients and
    # channels with weight 1 / (lmax + 1).
    variance = np.mean(centered**2, axis=-1) / (lmax + 1)
    for ell in range(1, lmax + 1):
        block = x[:, ell**2 : (ell + 1) ** 2, 0, :]
        variance = variance + np.mean(block**2, axis=(1, 2)) / (lmax + 1)
    inv_rms = 1.0 / np.sqrt(variance + norm.eps)
    out = np.empty_like(x)
    out[:, 0, 0, :] = (row - mean) * inv_rms[:, None] * norm.adam_scale[
        0, 0
    ] + norm.bias[0]
    for ell in range(1, lmax + 1):
        out[:, ell**2 : (ell + 1) ** 2, 0, :] = (
            x[:, ell**2 : (ell + 1) ** 2, 0, :]
            * inv_rms[:, None, None]
            * norm.adam_scale[ell, 0]
        )
    return out


def make_norm(lmax: int, channels: int, rng: np.random.Generator) -> EquivariantRMSNorm:
    """Return a norm with non-trivial affine parameters."""
    norm = EquivariantRMSNorm(lmax, channels, eps=1e-5, precision="float64")
    norm.adam_scale = rng.uniform(0.5, 1.5, norm.adam_scale.shape)
    norm.bias = rng.normal(size=norm.bias.shape)
    return norm


@pytest.mark.parametrize("lmax", [1, 2, 3])
def test_norm_matches_definition(lmax: int) -> None:
    """The masked implementation reproduces the degree-wise statistics."""
    rng = np.random.default_rng(11)
    norm = make_norm(lmax, 6, rng)
    x = rng.normal(size=(4, (lmax + 1) ** 2, 1, 6)) * 0.3
    np.testing.assert_allclose(
        norm.call(x), reference_norm(norm, x), rtol=1e-12, atol=1e-12
    )


def test_norm_reads_degree_axis_through_mask() -> None:
    """The norm traces without slicing and is independent of the input layout."""
    rng = np.random.default_rng(13)
    norm = make_norm(2, 6, rng)
    x = torch.as_tensor(rng.normal(size=(5, 9, 1, 6)))
    graph = make_fx(lambda features: norm.call(features))(x)
    targets = {
        str(node.target) for node in graph.graph.nodes if node.op == "call_function"
    }
    assert not any("slice" in t or "select.int" in t for t in targets), targets
    strided = x.permute(3, 1, 2, 0).contiguous().permute(3, 1, 2, 0)
    assert not strided.is_contiguous()
    torch.testing.assert_close(norm.call(strided), norm.call(x), rtol=0, atol=1e-13)


def test_norm_gradients() -> None:
    """First and second feature derivatives agree with finite differences."""
    rng = np.random.default_rng(17)
    norm = make_norm(2, 3, rng)
    x = torch.as_tensor(rng.normal(size=(2, 9, 1, 3)), dtype=torch.float64)
    x.requires_grad_()
    assert torch.autograd.gradcheck(norm.call, (x,))
    assert torch.autograd.gradgradcheck(norm.call, (x,))
