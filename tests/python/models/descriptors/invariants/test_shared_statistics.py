# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared descriptor weights, task-specific pair masks and pooled statistics."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.assembly.sharing import (
    SharedGroup,
    SharedReference,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
    DescrptSeAttenV2,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
    RepFlowArgs,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.stats.moments import (
    StatItem,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.descriptors.invariants.descriptor_checks import (
    NSEL,
    NTYPES,
    RCUT,
    RCUT_SMTH,
    SEL,
    sample_graph,
    set_statistics,
)

_EMBEDDED = {
    DescrptDPA1: ("se_atten",),
    DescrptSeAttenV2: ("se_atten",),
    DescrptDPA2: ("repinit", "repinit_three_body", "repformers"),
    DescrptDPA3: ("repflows",),
    DescrptSeTTebd: ("se_ttebd",),
}


def _descriptor(
    cls: type, seed: int, *, exclude: bool = False, fix_stat_std: float = 0.0
) -> torch.nn.Module:
    options = {"seed": seed, "exclude_types": [(0, 1)] if exclude else []}
    if cls is DescrptDPA2:
        repinit = RepinitArgs(
            rcut=RCUT,
            rcut_smth=RCUT_SMTH,
            nsel=NSEL,
            set_davg_zero=False,
            tebd_input_mode="strip",
            use_three_body=True,
            three_body_sel=5,
            three_body_rcut=RCUT,
            three_body_rcut_smth=RCUT_SMTH,
        )
        repformer = RepformerArgs(
            rcut=RCUT / 2,
            rcut_smth=RCUT_SMTH,
            nsel=NSEL // 2,
            nlayers=2,
            g1_dim=20,
            g2_dim=10,
            axis_neuron=4,
            set_davg_zero=False,
        )
        descriptor = cls(NTYPES, repinit, repformer, **options)
    elif cls is DescrptDPA3:
        flow = RepFlowArgs(
            n_dim=20,
            e_dim=10,
            a_dim=8,
            nlayers=2,
            e_rcut=RCUT,
            e_rcut_smth=RCUT_SMTH,
            e_sel=NSEL,
            a_rcut=RCUT - 0.1,
            a_rcut_smth=RCUT_SMTH,
            a_sel=NSEL - 1,
            axis_neuron=4,
            smooth_edge_update=True,
            fix_stat_std=fix_stat_std,
        )
        descriptor = cls(NTYPES, flow, **options)
    elif cls is DescrptHybrid:
        descriptor = cls(
            list=[
                child(RCUT, RCUT_SMTH, SEL, **options)
                for child in (DescrptSeA, DescrptSeR)
            ]
        )
    elif cls in _EMBEDDED:
        descriptor = cls(RCUT, RCUT_SMTH, NSEL, NTYPES, set_davg_zero=False, **options)
    else:
        descriptor = cls(RCUT, RCUT_SMTH, SEL, **options)
    return descriptor.to(default_device())


@pytest.mark.parametrize(
    "cls", [DescrptSeA, DescrptSeR, DescrptSeT, *_EMBEDDED, DescrptHybrid]
)
@pytest.mark.usefixtures("deterministic_reductions")
def test_task_exclusions_and_shared_parameters(cls: type) -> None:
    """Binding the weights leaves each branch's exclusion policy intact."""
    base = _descriptor(cls, GLOBAL_SEED)
    link = _descriptor(cls, GLOBAL_SEED + 1, exclude=True)
    reference = _descriptor(cls, GLOBAL_SEED, exclude=True)
    set_statistics(base)
    set_statistics(reference)
    inputs = sample_graph(base, "float64")
    original = base.call_graph(*inputs)
    excluded = reference.call_graph(*inputs)
    assert not torch.equal(original.invariant, excluded.invariant)

    link.share_params(base, shared_level=0, resume=True)
    parameters = dict(base.named_parameters())
    shared = dict(link.named_parameters())
    assert parameters and parameters.keys() == shared.keys()
    for name, parameter in parameters.items():
        assert shared[name] is parameter, name
    torch.testing.assert_close(base.call_graph(*inputs), original, atol=0, rtol=0)
    torch.testing.assert_close(link.call_graph(*inputs), excluded, atol=0, rtol=0)
    with pytest.raises(NotImplementedError):
        link.share_params(base, shared_level=2 if cls in _EMBEDDED else 1)


def _samples(block: torch.nn.Module, rng: np.random.Generator, size: int) -> dict:
    """Assign raw moments with different values per type and radial/angular channel."""
    channels = "r" if block.get_stat_mean_and_stddev()[0].shape[-1] == 1 else "ra"
    data = {
        f"{channel}_{i}": rng.normal(size=size)
        for i in range(NTYPES)
        for channel in channels
    }
    block.stats = {
        key: StatItem(size, values.sum(), values @ values)
        for key, values in data.items()
    }
    return data


def _bind_descriptors(
    *tasks: tuple[torch.nn.Module, float], resume: bool = False
) -> None:
    """Bind a fully shared descriptor group in registration order."""
    models = {}
    links = []
    probabilities = {}
    for index, (descriptor, probability) in enumerate(tasks):
        task = str(index)
        fitting = EnergyFittingNet(NTYPES, descriptor.get_dim_out(), neuron=[8])
        models[task] = EnergyModel(
            descriptor=descriptor, fitting=fitting, type_map=["O", "H"]
        )
        probabilities[task] = probability
        links.append(SharedReference(task, "descriptor"))
    TaskModels(models).share_params(
        {"body": SharedGroup(tuple(links))}, probabilities, resume=resume
    )


def _check_pooled_statistics(
    block: torch.nn.Module, samples: list[dict], probabilities: list[float]
) -> None:
    """Use weighted observations directly, independently of the moment merger."""
    offset, scale = block.get_stat_mean_and_stddev()
    expected_mean = np.zeros(offset.shape)
    expected_scale = np.zeros(scale.shape)
    assert block.stats.keys() == samples[0].keys()
    for key, stat in block.stats.items():
        values = np.concatenate([sample[key] for sample in samples])
        weights = np.repeat(probabilities, [len(sample[key]) for sample in samples])
        np.testing.assert_allclose(
            [stat.number, stat.sum, stat.squared_sum],
            [weights.sum(), weights @ values, weights @ (values**2)],
            rtol=0,
            atol=1e-10,
        )
        mean = np.average(values, weights=weights)
        channel, index = key.split("_")
        if channel == "r":
            if not block.set_davg_zero:
                expected_mean[int(index), :, 0] = mean
            expected_scale[int(index), :, 0] = np.sqrt(
                np.average((values - mean) ** 2, weights=weights)
            )
        else:
            expected_scale[int(index), :, 1:] = np.sqrt(
                np.average(values**2, weights=weights)
            )
    np.testing.assert_allclose(offset.cpu().numpy(), expected_mean, rtol=1e-10)
    np.testing.assert_allclose(scale.cpu().numpy(), expected_scale, rtol=1e-10)


@pytest.mark.parametrize(
    ("cls", "paths"),
    [
        (DescrptHybrid, ("descrpt_list.0", "descrpt_list.1")),
        (DescrptSeT, ("",)),
        *_EMBEDDED.items(),
    ],
)
def test_pooled_statistics(cls: type, paths: tuple[str, ...]) -> None:
    """Pool unequal sample counts per block and reuse the result on restart."""
    rng = np.random.default_rng(GLOBAL_SEED)
    base = _descriptor(cls, GLOBAL_SEED)
    linked = _descriptor(cls, GLOBAL_SEED + 1)
    resumed = _descriptor(cls, GLOBAL_SEED + 2)
    samples = {}
    for path in paths:
        samples[path] = [
            _samples(base.get_submodule(path), rng, 7),
            _samples(linked.get_submodule(path), rng, 11),
        ]
        _samples(resumed.get_submodule(path), rng, 13)

    _bind_descriptors((base, 1.0), (linked, 0.6))
    _bind_descriptors((base, 1.0), (resumed, 0.6), resume=True)
    for path in paths:
        block = base.get_submodule(path)
        _check_pooled_statistics(block, samples[path], [1.0, 0.6])
        mean, std = block.get_stat_mean_and_stddev()
        for replica in (linked, resumed):
            other = replica.get_submodule(path)
            offset, scale = other.get_stat_mean_and_stddev()
            assert offset is mean and scale is std


@pytest.mark.parametrize("cls", tuple(_EMBEDDED))
def test_only_type_embedding_is_shared(cls: type) -> None:
    base = _descriptor(cls, GLOBAL_SEED)
    link = _descriptor(cls, GLOBAL_SEED + 1)
    set_statistics(base)
    original = dict(link.named_parameters())
    rng = np.random.default_rng(GLOBAL_SEED)
    buffers = []
    for path in _EMBEDDED[cls]:
        for descriptor, count in ((base, 7), (link, 11)):
            block = descriptor.get_submodule(path)
            _samples(block, rng, count)
            mean, std = block.get_stat_mean_and_stddev()
            buffers.append((block, (mean.clone(), std.clone())))
    link.share_params(base, shared_level=1)
    parameters = dict(base.named_parameters())
    assert any(name.startswith("type_embedding.") for name in parameters)
    for name, value in link.named_parameters():
        owner = parameters if name.startswith("type_embedding.") else original
        assert value is owner[name], name
    for block, expected in buffers:
        torch.testing.assert_close(
            block.get_stat_mean_and_stddev(), expected, atol=0, rtol=0
        )


def test_chained_merges_keep_the_original_buffers() -> None:
    """The first replica must see contributions from subsequent tasks."""
    rng = np.random.default_rng(GLOBAL_SEED)
    base, first, second = [
        DescrptSeA(RCUT, RCUT_SMTH, SEL, seed=seed, set_davg_zero=True).to(
            default_device()
        )
        for seed in range(3)
    ]
    samples = [
        _samples(block, rng, count)
        for block, count in ((base, 8), (first, 5), (second, 13))
    ]
    _bind_descriptors((base, 1.0), (first, 0.5), (second, 0.3))
    for link in (first, second):
        assert link.davg is base.davg and link.dstd is base.dstd
    _check_pooled_statistics(base, samples, [1.0, 0.5, 0.3])


def test_unmatched_species_quotas_keep_local_statistics() -> None:
    """Equal tensor widths can still represent different neighbor slots."""
    base = _descriptor(DescrptSeA, GLOBAL_SEED)
    link = DescrptSeA(RCUT, RCUT_SMTH, [4, 3], seed=GLOBAL_SEED + 1).to(
        default_device()
    )
    sampled = _descriptor(DescrptSeA, GLOBAL_SEED + 2)
    rng = np.random.default_rng(GLOBAL_SEED)
    _samples(base, rng, 3)
    _samples(link, rng, 7)
    expected = _samples(sampled, rng, 5)
    original = link.davg.clone()
    _bind_descriptors((base, 0.0), (link, 0.25), (sampled, 0.75))
    _check_pooled_statistics(base, [expected], [1.0])
    assert sampled.davg is base.davg and sampled.dstd is base.dstd
    torch.testing.assert_close(link.davg, original, rtol=0, atol=0)
    assert link.davg is not base.davg
    assert link.dstd is not base.dstd


def test_missing_and_fixed_statistics() -> None:
    """Missing observations and prescribed normalization leave the owner's data intact."""
    base = _descriptor(DescrptSeA, GLOBAL_SEED)
    link = _descriptor(DescrptSeA, GLOBAL_SEED + 1)
    set_statistics(base)
    original = base.davg.clone(), base.dstd.clone()
    _bind_descriptors((base, 1.0), (link, 1.0))
    assert link.davg is base.davg and link.dstd is base.dstd
    torch.testing.assert_close(
        link.get_stat_mean_and_stddev(), original, atol=0, rtol=0
    )

    rng = np.random.default_rng(GLOBAL_SEED)
    fixed = _descriptor(DescrptDPA3, GLOBAL_SEED, fix_stat_std=0.3)
    other = _descriptor(DescrptDPA3, GLOBAL_SEED + 1, fix_stat_std=0.3)
    _samples(fixed.repflows, rng, 5)
    _samples(other.repflows, rng, 7)
    original = fixed.repflows.mean.clone(), fixed.repflows.stddev.clone()
    _bind_descriptors((fixed, 1.0), (other, 1.0))
    torch.testing.assert_close(
        other.repflows.get_stat_mean_and_stddev(), original, atol=0, rtol=0
    )
