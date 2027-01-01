# SPDX-License-Identifier: LGPL-3.0-or-later
"""Normalization of frame and atomic inputs across systems and tasks."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.stat_cache import (
    DirectoryCache,
)


def _samples(seed: int) -> list[dict]:
    """Vary frame and atom counts independently and include a nearly constant input."""
    rng = np.random.default_rng(seed)
    return [
        {
            "fparam": rng.normal([seed, 10, 100], [2, 0.4, 1e-5], (nf, 1, 3)),
            "aparam": rng.normal([5, seed, 50], [1, 0.5, 1e-5], (nf, na, 3)),
            "find_fparam": True,
            "find_aparam": True,
        }
        for nf, na in ((5, 10), (2, 100))
    ]


def _check_statistics(
    fitting: EnergyFittingNet,
    name: str,
    arrays: list[np.ndarray],
    probabilities: list[float],
    protection: float = 1e-2,
) -> None:
    """Weight each observation by its task probability before taking the variance."""
    values = np.concatenate(arrays)
    weights = np.repeat(probabilities, [len(rows) for rows in arrays])
    avg = np.average(values, axis=0, weights=weights)
    std = np.sqrt(np.average((values - avg) ** 2, axis=0, weights=weights))
    np.testing.assert_almost_equal(to_numpy_array(getattr(fitting, f"{name}_avg")), avg)
    np.testing.assert_almost_equal(
        to_numpy_array(getattr(fitting, f"{name}_inv_std")),
        1 / np.maximum(std, protection),
    )


def test_common_input_sample(tmp_path: Path) -> None:
    """Both normalizations consume one draw and update existing buffers in place."""
    fitting = EnergyFittingNet(2, 8, neuron=[8], numb_fparam=3, numb_aparam=3, seed=1)
    data = _samples(1)
    # Single-precision inputs retain unit differences at this scale.
    data[1]["fparam"] = data[1]["fparam"].astype(np.float32)
    data[1]["fparam"][:, 0, 0] = [10000, 10001]
    data[0]["fparam"][:, 0, 0] = 10000
    data[0]["aparam"][0, 0] = 0
    for system in data:
        system["aparam"][:, ::2, 0] = 1e8 - 0.125
        system["aparam"][:, 1::2, 0] = 1e8 + 0.125
    real_atoms = [system["aparam"].reshape(-1, 3) for system in data]
    data[0]["aparam"] = np.pad(
        data[0]["aparam"], ((0, 0), (0, 1), (0, 0)), constant_values=np.nan
    )
    data[0]["atype"] = np.zeros((5, 11), dtype=int)
    data[0]["atype"][:, -1] = -1
    calls = 0

    def sample() -> list[dict]:
        nonlocal calls
        calls += 1
        return data

    buffers = {
        name: getattr(fitting, name)
        for name in ("fparam_avg", "fparam_inv_std", "aparam_avg", "aparam_inv_std")
    }
    fitting.compute_input_stats(
        sample, stat_file_path=DirectoryCache(str(tmp_path), "a")
    )
    assert calls == 1
    for name, buffer in buffers.items():
        assert getattr(fitting, name) is buffer
    frames = [system["fparam"].reshape(-1, 3) for system in data]
    _check_statistics(fitting, "fparam", frames, [1.0, 1.0])
    _check_statistics(fitting, "aparam", real_atoms, [1.0, 1.0])
    restored = EnergyFittingNet(2, 8, neuron=[8], numb_fparam=3, numb_aparam=3, seed=1)
    restored.compute_input_stats(
        sample, stat_file_path=DirectoryCache(str(tmp_path), "r")
    )
    assert calls == 1
    for name, buffer in buffers.items():
        np.testing.assert_array_equal(
            to_numpy_array(getattr(restored, name)), to_numpy_array(buffer)
        )


@pytest.mark.parametrize(
    "invalid",
    [np.array([[0.0, 4.0, 1.0]]), np.ones((1, 3), dtype=bool)],
)
def test_unusable_parameter_statistics(tmp_path: Path, invalid: np.ndarray) -> None:
    """An invalid cache is rejected in read mode and recomputed in update mode."""
    fitting = EnergyFittingNet(1, 4, neuron=[4], numb_fparam=1, seed=1)
    path = DirectoryCache(str(tmp_path), "a")
    moments = path / "fparam_centered_moments"
    moments.save_numpy(invalid)
    sample = [{"fparam": np.array([[2.0], [6.0]]), "find_fparam": True}]
    with pytest.raises(ValueError, match="Invalid fparam statistics"):
        fitting.compute_input_stats(
            sample, stat_file_path=DirectoryCache(str(tmp_path), "r")
        )
    fitting.compute_input_stats(sample, stat_file_path=path)
    np.testing.assert_array_equal(moments.load_numpy(), [[2.0, 4.0, 8.0]])


def test_padding_does_not_overflow_half_precision_gradients() -> None:
    """A padded zero would normalize to -100000 outside the FP16 range."""
    descriptor = DescrptSeA(2.2, 0.4, [3, 3], neuron=[4], axis_neuron=2, seed=2)
    head = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        precision="float16",
        numb_aparam=1,
        neuron=[8],
        seed=17,
    )
    model = EnergyModel(descriptor, head, type_map=["H", "O"]).to(default_device())
    types = torch.tensor([[0, 1, -1]], device=default_device())
    coord = torch.tensor(
        [[[0.0, 0, 0], [1.5, 0, 0], [0, 0, 0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    params = coord.new_tensor([[[1000.0], [1000.0], [0.0]]])
    head.compute_input_stats([{"atype": types, "aparam": params, "find_aparam": True}])

    def gradients(n: int) -> tuple[torch.Tensor, ...]:
        result = forward_graph(model, coord[:, :n], types[:, :n], aparam=params[:, :n])
        return torch.autograd.grad(result["energy"].sum(), tuple(head.parameters()))

    torch.testing.assert_close(gradients(3), gradients(2))


@pytest.mark.parametrize("resume", [False, True])
def test_shared_normalization(resume: bool) -> None:
    """Restart reuses the stored values without counting a task twice."""
    options = {"neuron": [8], "numb_fparam": 3, "numb_aparam": 3}
    base = EnergyFittingNet(2, 8, **options, seed=1).to(default_device())
    link = EnergyFittingNet(2, 8, **options, seed=2).to(default_device())
    data = [_samples(1), _samples(2)[:1]]
    for index, task in enumerate(data):
        for system in task:
            system["fparam"][:, 0, 1] = 1e8 + 0.25 * index
    base.compute_input_stats(data[0])
    link.compute_input_stats(data[1])
    before = {name: value.clone() for name, value in base.named_buffers()}
    if not resume:
        wrong_width = EnergyFittingNet(2, 9, **options, seed=3).to(default_device())
        wrong_width.compute_input_stats(data[1])
        with pytest.raises(ValueError, match="dim_descrpt"):
            wrong_width.share_params(base, shared_level=0)
        torch.testing.assert_close(dict(base.named_buffers()), before, atol=0, rtol=0)
        assert set(wrong_width.nets.parameters()).isdisjoint(base.nets.parameters())

    link.share_params(base, shared_level=0, model_prob=0.6, resume=resume)
    for name, parameter in base.nets.named_parameters():
        assert link.nets.get_parameter(name) is parameter
    for name in ("fparam", "aparam"):
        assert len(base.get_param_stats()[name]) == 3
        for suffix in ("avg", "inv_std"):
            key = f"{name}_{suffix}"
            assert getattr(link, key) is getattr(base, key)
            if resume:
                torch.testing.assert_close(
                    getattr(base, key), before[key], atol=0, rtol=0
                )
        rows = [
            np.concatenate([system[name].reshape(-1, 3) for system in task])
            for task in data
        ]
        _check_statistics(base, name, rows, [1.0, 0.0 if resume else 0.6])


def test_parameter_cache_respects_default_and_mask(tmp_path: Path) -> None:
    """A changed frame default changes its moments. A mask needs no moments."""
    for value in (1.0, 5.0):
        descriptor = DescrptSeA(2.2, 0.4, [3], neuron=[4], axis_neuron=2, seed=2)
        head = EnergyFittingNet(
            1,
            descriptor.get_dim_out(),
            neuron=[8],
            numb_fparam=1,
            default_fparam=[value],
            numb_aparam=1,
            use_aparam_as_mask=True,
            seed=17,
        )
        model = EnergyModel(descriptor, head, type_map=["H"])
        sample = {
            "atype": np.array([[0]]),
            "find_fparam": False,
            "aparam": np.array([[[1.0]]]),
            "find_aparam": True,
        }
        sampler = model.atomic_model.prepare_stat_sampler([sample])
        head.compute_input_stats(sampler, stat_file_path=DirectoryCache(tmp_path, "a"))
        np.testing.assert_array_equal(to_numpy_array(head.fparam_avg), [value])
    assert not list(tmp_path.rglob("aparam_centered_moments"))
