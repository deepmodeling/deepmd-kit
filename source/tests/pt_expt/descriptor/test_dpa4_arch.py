# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element priors for DPA4 type and environment embeddings."""

from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.embedding import (
    ElementPrior,
    EnvironmentInitialEmbedding,
    SeZMTypeEmbedding,
)
from deepmd.pt_expt.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.utils.element_prior import (
    ELEMENT_PRIOR_FEATURES,
    element_descriptors,
    element_prior,
    standardize_descriptors,
    subshell_occupations,
    valence_occupations,
)
from deepmd.utils.model_preset import (
    get_model_preset,
)
from deepmd.utils.model_preset_data import (
    PERIODIC_TABLE,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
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
    from deepmd.utils.element_radii import (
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


def _descriptor_options(precision: str, nsel: int, rcut: float) -> dict:
    """The dpa4.5-nano preset, small enough for a random cluster."""
    options = get_model_preset("dpa4.5-nano-v20261111")["descriptor"]
    for key in ("type", "add_chg_spin_ebd", "default_chg_spin"):
        options.pop(key, None)
    options.update(
        ntypes=2,
        type_map=["O", "H"],
        sel=[nsel],
        rcut=rcut,
        basis_type="gaussian/fix",
        n_radial=8,
        precision=precision,
        seed=29,
        use_element_prior=True,
    )
    return options


def _cluster(
    rng: np.random.Generator, n_atoms: int, nsel: int, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A non-periodic random cluster with a dense neighbor list."""
    coord = rng.uniform(0.0, 3.2, size=(n_atoms, 3))
    atype = rng.integers(0, 2, size=n_atoms)
    dist = np.linalg.norm(coord[:, None] - coord[None], axis=-1)
    nlist = np.full((n_atoms, nsel), -1, dtype=np.int64)
    for i in range(n_atoms):
        order = [j for j in np.argsort(dist[i]) if j != i and dist[i, j] < rcut]
        nlist[i, : len(order[:nsel])] = order[:nsel]
    return coord.reshape(1, -1), atype.reshape(1, -1), nlist.reshape(1, n_atoms, nsel)


def _output_and_gradient(
    descriptor: DescrptDPA4, inputs: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Descriptor output and the coordinate gradient of its squared norm."""
    coord, atype, nlist = inputs
    coord = torch.tensor(coord, dtype=torch.float64, requires_grad=True)
    atype = torch.tensor(atype, dtype=torch.int64)
    nlist = torch.tensor(nlist, dtype=torch.int64)
    output = descriptor(coord, atype, nlist)[0]
    gradient = torch.autograd.grad(output.square().sum(), coord)[0]
    return output.detach().numpy(), gradient.detach().numpy()


def _priors(descriptor: DescrptDPA4) -> list[ElementPrior]:
    """The element priors of a descriptor, in construction order."""
    return [
        module
        for module in descriptor.modules()
        if module.__class__.__name__ == "ElementPrior"
    ]


def _randomized_descriptor(seed: int) -> dict:
    """Serialized dpa4.5-nano with every zero-initialized table filled."""
    data = DescrptDPA4(**_descriptor_options("float64", 12, 4.0)).serialize()
    return jitter_zero_arrays(data, np.random.default_rng(seed))


def test_descriptor_zero_init_is_bitwise_identical() -> None:
    """The whole descriptor is unchanged by a zero projection."""
    options = _descriptor_options("float64", 12, 4.0)
    armed = DescrptDPA4(**options).to("cpu").eval()
    plain = DescrptDPA4(**{**options, "use_element_prior": False}).to("cpu").eval()
    inputs = _cluster(np.random.default_rng(41), 10, 12, 4.0)
    for prior in _priors(armed):
        assert torch.count_nonzero(prior()) == 0
    np.testing.assert_array_equal(
        _output_and_gradient(armed, inputs)[0],
        _output_and_gradient(plain, inputs)[0],
    )
    np.testing.assert_array_equal(
        _output_and_gradient(armed, inputs)[1],
        _output_and_gradient(plain, inputs)[1],
    )


def test_fold_matches_the_unfolded_descriptor() -> None:
    """Folding the prior into the tables leaves output and gradient unchanged."""
    data = _randomized_descriptor(seed=43)
    reference = DescrptDPA4.deserialize(data).to("cpu").eval()
    folded = DescrptDPA4.deserialize(data).to("cpu").eval()
    priors = _priors(folded)
    assert len(priors) == 2
    # The randomized tree carries a live projection, so the fold is observable.
    assert any(np.abs(prior().detach().cpu().numpy()).max() > 0 for prior in priors)
    inputs = _cluster(np.random.default_rng(47), 10, 12, 4.0)
    expected_output, expected_gradient = _output_and_gradient(reference, inputs)
    assert np.abs(expected_gradient).max() > 1e-9
    for module in folded.modules():
        if hasattr(module, "fold_element_prior"):
            module.fold_element_prior()
    output, gradient = _output_and_gradient(folded, inputs)
    np.testing.assert_array_equal(output, expected_output)
    np.testing.assert_array_equal(gradient, expected_gradient)
    assert all(
        module._folded_table is not None
        for module in folded.modules()
        if hasattr(module, "fold_element_prior")
    )


def test_prepare_cuda_freeze_folds_every_prior() -> None:
    """The freeze preparation of the descriptor folds both tables."""
    descriptor = DescrptDPA4.deserialize(_randomized_descriptor(seed=53)).to("cpu")
    descriptor.eval()
    assert len(_priors(descriptor)) == 2
    descriptor.prepare_cuda_freeze()
    for name in (
        "type_embedding",
        "env_seed_embedding.env_type_embed",
    ):
        embedding = descriptor
        for part in name.split("."):
            embedding = getattr(embedding, part)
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
