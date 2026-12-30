# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for probability-weighted stat merging in descriptor share_params."""

from typing import (
    ClassVar,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa2 import (
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStatSe,
    merge_env_stat,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.model.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.model.descriptor.dpa2 import (
    DescrptDPA2,
)
from deepmd.model.descriptor.dpa3 import (
    DescrptDPA3,
)
from deepmd.model.descriptor.hybrid import (
    DescrptHybrid,
)
from deepmd.model.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.model.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.model.descriptor.se_t import (
    DescrptSeT,
)
from deepmd.model.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)

from ...seed import (
    GLOBAL_SEED,
)


def _make_stats(ntypes: int, last_dim: int, rng: np.random.Generator) -> dict:
    """Create synthetic StatItem stats for an env mat descriptor.

    The stats dict has keys "r_{i}" and optionally "a_{i}" for each type,
    matching the EnvMatStatSe convention.
    """
    stats = {}
    for ti in range(ntypes):
        # Use moderate values to avoid zero-division
        n = rng.uniform(100, 500)
        s = rng.uniform(-10, 10)
        sq = s**2 / n + rng.uniform(0.01, 1.0)  # ensure variance > 0
        stats[f"r_{ti}"] = StatItem(number=n, sum=s, squared_sum=sq * n)
        if last_dim == 4:
            n_a = rng.uniform(100, 500)
            s_a = rng.uniform(-10, 10)
            sq_a = s_a**2 / n_a + rng.uniform(0.01, 1.0)
            stats[f"a_{ti}"] = StatItem(number=n_a, sum=s_a, squared_sum=sq_a * n_a)
    return stats


def _compute_expected_buffers(descriptor, merged_stats, last_dim):
    """Compute expected mean/stddev from merged stats using EnvMatStatSe."""
    env_stat = EnvMatStatSe(descriptor)
    env_stat.stats = merged_stats
    mean, stddev = env_stat()
    return mean, stddev


def _merge_stats(base_stats, link_stats, model_prob):
    """Manually merge stats dicts."""
    merged = {}
    for kk in base_stats:
        merged[kk] = base_stats[kk] + link_stats[kk] * model_prob
    return merged


@pytest.mark.parametrize(
    ("descriptor", "last_dim", "model_prob"),
    [(DescrptSeA, 4, 0.6), (DescrptSeR, 1, 1.0), (DescrptSeT, 4, 0.1)],
)
@pytest.mark.parametrize("resume", [False, True])
def test_se_stat_merge(
    descriptor: type, last_dim: int, model_prob: float, resume: bool
) -> None:
    """Sharing aliases SE buffers and preserves checkpoint statistics on resume."""
    base = descriptor(2.2, 0.4, [5, 2], seed=GLOBAL_SEED).to(env.DEVICE)
    link = descriptor(2.2, 0.4, [5, 2], seed=GLOBAL_SEED + 1).to(env.DEVICE)
    rng = np.random.default_rng(GLOBAL_SEED)
    base.stats = _make_stats(2, last_dim, rng)
    link.stats = _make_stats(2, last_dim, rng)
    mean = rng.normal(size=(2, 7, last_dim))
    stddev = 0.1 + np.abs(rng.normal(size=mean.shape))
    base.davg = torch.tensor(mean, device=env.DEVICE)
    base.dstd = torch.tensor(stddev, device=env.DEVICE)
    stats = base.stats
    if not resume:
        stats = _merge_stats(base.stats, link.stats, model_prob)
        mean, stddev = _compute_expected_buffers(base, stats, last_dim)

    link.share_params(base, shared_level=0, model_prob=model_prob, resume=resume)

    np.testing.assert_allclose(base.davg.detach().cpu().numpy(), mean, rtol=1e-10)
    np.testing.assert_allclose(base.dstd.detach().cpu().numpy(), stddev, rtol=1e-10)
    for key, item in stats.items():
        assert abs(base.stats[key].number - item.number) < 1e-10
        assert abs(base.stats[key].sum - item.sum) < 1e-10
    for key, buffer in base._buffers.items():
        assert link._buffers[key] is buffer, key


def test_se_sharing_without_statistics() -> None:
    """Missing statistics leave initialized buffers unchanged."""
    base = DescrptSeA(2.2, 0.4, [5, 2], seed=GLOBAL_SEED).to(env.DEVICE)
    link = DescrptSeA(2.2, 0.4, [5, 2], seed=GLOBAL_SEED + 1).to(env.DEVICE)
    assert getattr(base, "stats", None) is None
    base.davg.fill_(0.25)
    initial = base.davg.clone()
    link.share_params(base, shared_level=0, model_prob=0.6, resume=False)
    torch.testing.assert_close(base.davg, initial, rtol=0, atol=0)
    assert link.davg is base.davg


class TestStatMergeDPA1:
    """Test stat merging for DPA1 descriptor (se_atten block has mean/stddev)."""

    rcut = 2.2
    rcut_smth = 0.4
    sel = 7

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.rng = np.random.default_rng(GLOBAL_SEED + 300)
        self.ntypes = 2
        self.nnei = self.sel
        self.last_dim = 4

    def _make_descriptor(self, seed):
        return DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            self.sel,
            self.ntypes,
            seed=seed,
        ).to(self.device)

    @pytest.mark.parametrize("model_prob", [0.6, 1.0])  # probability weight
    def test_stat_merge(self, model_prob) -> None:
        """Verify merged mean/stddev on se_atten block match expected values."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)

        dd_base.se_atten.stats = base_stats
        dd_link.se_atten.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        stddev0 = 0.1 + np.abs(
            self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        )
        dd_base.se_atten.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        dd_base.se_atten.stddev = torch.tensor(
            stddev0, dtype=torch.float64, device=self.device
        )

        merged_stats = _merge_stats(base_stats, link_stats, model_prob)
        expected_mean, expected_stddev = _compute_expected_buffers(
            dd_base.se_atten, merged_stats, self.last_dim
        )

        dd_link.share_params(
            dd_base, shared_level=0, model_prob=model_prob, resume=False
        )

        np.testing.assert_allclose(
            dd_base.se_atten.mean.detach().cpu().numpy(), expected_mean, rtol=1e-10
        )
        np.testing.assert_allclose(
            dd_base.se_atten.stddev.detach().cpu().numpy(), expected_stddev, rtol=1e-10
        )

    def test_resume_skips_merge(self) -> None:
        """resume=True should skip stat merging on se_atten block."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.se_atten.stats = base_stats
        dd_link.se_atten.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        stddev0 = 0.1 + np.abs(
            self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        )
        dd_base.se_atten.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        dd_base.se_atten.stddev = torch.tensor(
            stddev0, dtype=torch.float64, device=self.device
        )
        original_mean = dd_base.se_atten.mean.clone()

        dd_link.share_params(dd_base, shared_level=0, model_prob=0.6, resume=True)

        np.testing.assert_allclose(
            dd_base.se_atten.mean.detach().cpu().numpy(),
            original_mean.detach().cpu().numpy(),
        )

    def test_level1_no_merge(self) -> None:
        """Level 1 shares type_embedding only, no stat merging."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.se_atten.stats = base_stats
        dd_link.se_atten.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        dd_base.se_atten.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        original_mean = dd_base.se_atten.mean.clone()

        dd_link.share_params(dd_base, shared_level=1, model_prob=0.6, resume=False)

        # type_embedding shared
        assert dd_link._modules["type_embedding"] is dd_base._modules["type_embedding"]
        # se_atten NOT shared
        assert dd_link._modules["se_atten"] is not dd_base._modules["se_atten"]
        # stats unchanged
        np.testing.assert_allclose(
            dd_base.se_atten.mean.detach().cpu().numpy(),
            original_mean.detach().cpu().numpy(),
        )


class TestStatMergeDPA2:
    """Statistics for DPA2 repinit, three-body and repformer blocks."""

    rcut = 2.2
    rcut_smth = 0.4
    sel_mix: ClassVar = [7]

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.rng = np.random.default_rng(GLOBAL_SEED + 350)
        self.ntypes = 2
        self.nnei = sum(self.sel_mix)
        self.last_dim = 4

    def _make_descriptor(self, seed: int, three_body: bool = False) -> DescrptDPA2:
        repinit = RepinitArgs(
            rcut=self.rcut,
            rcut_smth=self.rcut_smth,
            nsel=self.sel_mix,
            tebd_input_mode="strip",
            set_davg_zero=False,
            use_three_body=three_body,
            three_body_sel=5,
            three_body_rcut=self.rcut,
            three_body_rcut_smth=self.rcut_smth,
        )
        repformer = RepformerArgs(
            rcut=self.rcut / 2,
            rcut_smth=self.rcut_smth,
            nsel=self.nnei // 2,
            nlayers=3,
            g1_dim=20,
            g2_dim=10,
            axis_neuron=4,
            update_g1_has_conv=True,
            update_g1_has_drrd=False,
            update_g1_has_grrg=False,
            update_g1_has_attn=False,
            update_g2_has_g1g1=False,
            update_g2_has_attn=True,
            update_h2=False,
            attn1_hidden=20,
            attn1_nhead=2,
            attn2_hidden=10,
            attn2_nhead=2,
            attn2_has_gate=True,
            update_style="res_residual",
            set_davg_zero=False,
        )
        dd = DescrptDPA2(
            self.ntypes,
            repinit=repinit,
            repformer=repformer,
            smooth=True,
            exclude_types=[],
            add_tebd_to_repinit_out=False,
            seed=seed,
        ).to(self.device)
        return dd

    @pytest.mark.parametrize(
        ("three_body", "model_prob", "resume"),
        [
            (False, 0.6, False),
            (True, 0.6, False),
            (True, 1.0, False),
            (True, 0.6, True),
        ],
    )
    def test_stat_merge(
        self, three_body: bool, model_prob: float, resume: bool
    ) -> None:
        """Each block uses its own statistics and neighbor count when sharing."""
        base = self._make_descriptor(GLOBAL_SEED, three_body)
        link = self._make_descriptor(GLOBAL_SEED + 1, three_body)
        names = ["repinit", "repformers"]
        if three_body:
            names.append("repinit_three_body")
        expected = {}
        for name in names:
            block = getattr(base, name)
            other = getattr(link, name)
            block.stats = _make_stats(self.ntypes, self.last_dim, self.rng)
            other.stats = _make_stats(self.ntypes, self.last_dim, self.rng)
            mean = self.rng.normal(size=block.mean.shape)
            stddev = 0.1 + np.abs(self.rng.normal(size=block.stddev.shape))
            block.mean = torch.tensor(mean, device=self.device)
            block.stddev = torch.tensor(stddev, device=self.device)
            if resume:
                expected[name] = mean, stddev
            else:
                stats = _merge_stats(block.stats, other.stats, model_prob)
                expected[name] = _compute_expected_buffers(block, stats, self.last_dim)

        link.share_params(base, shared_level=0, model_prob=model_prob, resume=resume)

        for name, (mean, stddev) in expected.items():
            block = getattr(base, name)
            assert getattr(link, name) is block
            np.testing.assert_allclose(
                block.mean.detach().cpu().numpy(), mean, rtol=1e-10
            )
            np.testing.assert_allclose(
                block.stddev.detach().cpu().numpy(), stddev, rtol=1e-10
            )

    def test_level1_no_merge(self) -> None:
        """Level 1 shares type_embedding only, no stat merging."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.repinit.stats = base_stats
        dd_link.repinit.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        dd_base.repinit.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        original_mean = dd_base.repinit.mean.clone()

        dd_link.share_params(dd_base, shared_level=1, model_prob=0.6, resume=False)

        # type_embedding shared
        assert dd_link._modules["type_embedding"] is dd_base._modules["type_embedding"]
        # repinit NOT shared
        assert dd_link._modules["repinit"] is not dd_base._modules["repinit"]
        # stats unchanged
        np.testing.assert_allclose(
            dd_base.repinit.mean.detach().cpu().numpy(),
            original_mean.detach().cpu().numpy(),
        )


class TestStatMergeDPA3:
    """Test stat merging for DPA3 descriptor (repflows block has mean/stddev)."""

    rcut = 2.2
    rcut_smth = 0.4
    sel = 7

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.rng = np.random.default_rng(GLOBAL_SEED + 400)
        self.ntypes = 2
        self.nnei = self.sel
        self.last_dim = 4

    def _make_descriptor(self, seed, fix_stat_std=0.0):
        repflow = RepFlowArgs(
            n_dim=20,
            e_dim=10,
            a_dim=8,
            nlayers=3,
            e_rcut=self.rcut,
            e_rcut_smth=self.rcut_smth,
            e_sel=self.sel,
            a_rcut=self.rcut - 0.1,
            a_rcut_smth=self.rcut_smth,
            a_sel=self.sel - 1,
            axis_neuron=4,
            update_angle=True,
            update_style="res_residual",
            smooth_edge_update=True,
            fix_stat_std=fix_stat_std,
        )
        dd = DescrptDPA3(
            self.ntypes,
            repflow=repflow,
            seed=seed,
        ).to(self.device)
        # Override set_davg_zero for testing (default True in repflows)
        if fix_stat_std == 0.0:
            dd.repflows.set_davg_zero = False
        return dd

    @pytest.mark.parametrize("model_prob", [0.6, 1.0])  # probability weight
    def test_stat_merge(self, model_prob) -> None:
        """Verify merged mean/stddev on repflows block match expected values."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)

        dd_base.repflows.stats = base_stats
        dd_link.repflows.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        stddev0 = 0.1 + np.abs(
            self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        )
        dd_base.repflows.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        dd_base.repflows.stddev = torch.tensor(
            stddev0, dtype=torch.float64, device=self.device
        )

        merged_stats = _merge_stats(base_stats, link_stats, model_prob)
        expected_mean, expected_stddev = _compute_expected_buffers(
            dd_base.repflows, merged_stats, self.last_dim
        )

        dd_link.share_params(
            dd_base, shared_level=0, model_prob=model_prob, resume=False
        )

        np.testing.assert_allclose(
            dd_base.repflows.mean.detach().cpu().numpy(), expected_mean, rtol=1e-10
        )
        np.testing.assert_allclose(
            dd_base.repflows.stddev.detach().cpu().numpy(), expected_stddev, rtol=1e-10
        )

    def test_default_config_skips_merge(self) -> None:
        """Default DPA3 has set_davg_zero=True and set_stddev_constant=True, so merge is no-op."""
        dd_base = self._make_descriptor(GLOBAL_SEED, fix_stat_std=0.3)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1, fix_stat_std=0.3)
        # Restore defaults
        dd_base.repflows.set_davg_zero = True
        dd_link.repflows.set_davg_zero = True

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.repflows.stats = base_stats
        dd_link.repflows.stats = link_stats

        original_mean = dd_base.repflows.mean.clone()
        original_stddev = dd_base.repflows.stddev.clone()

        dd_link.share_params(dd_base, shared_level=0, model_prob=0.6, resume=False)

        # Buffers should be unchanged
        np.testing.assert_allclose(
            dd_base.repflows.mean.detach().cpu().numpy(),
            original_mean.detach().cpu().numpy(),
        )
        np.testing.assert_allclose(
            dd_base.repflows.stddev.detach().cpu().numpy(),
            original_stddev.detach().cpu().numpy(),
        )

    def test_resume_skips_merge(self) -> None:
        """resume=True should skip stat merging."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.repflows.stats = base_stats
        dd_link.repflows.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        stddev0 = 0.1 + np.abs(
            self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        )
        dd_base.repflows.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        dd_base.repflows.stddev = torch.tensor(
            stddev0, dtype=torch.float64, device=self.device
        )
        original_mean = dd_base.repflows.mean.clone()

        dd_link.share_params(dd_base, shared_level=0, model_prob=0.6, resume=True)

        np.testing.assert_allclose(
            dd_base.repflows.mean.detach().cpu().numpy(),
            original_mean.detach().cpu().numpy(),
        )


class TestStatMergeSeTTebd:
    """Test stat merging for se_t_tebd descriptor (se_ttebd block has mean/stddev)."""

    rcut = 2.2
    rcut_smth = 0.4
    sel: ClassVar = [5, 2]

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.rng = np.random.default_rng(GLOBAL_SEED + 500)
        self.ntypes = 2
        self.nnei = sum(self.sel)
        self.last_dim = 4

    def _make_descriptor(self, seed):
        dd = DescrptSeTTebd(
            self.rcut,
            self.rcut_smth,
            self.sel,
            self.ntypes,
            set_davg_zero=False,
            seed=seed,
        ).to(self.device)
        return dd

    @pytest.mark.parametrize("model_prob", [0.6, 1.0])  # probability weight
    def test_stat_merge(self, model_prob) -> None:
        """Verify merged mean/stddev on se_ttebd block match expected values."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)

        dd_base.se_ttebd.stats = base_stats
        dd_link.se_ttebd.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        stddev0 = 0.1 + np.abs(
            self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        )
        dd_base.se_ttebd.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        dd_base.se_ttebd.stddev = torch.tensor(
            stddev0, dtype=torch.float64, device=self.device
        )

        merged_stats = _merge_stats(base_stats, link_stats, model_prob)
        expected_mean, expected_stddev = _compute_expected_buffers(
            dd_base.se_ttebd, merged_stats, self.last_dim
        )

        dd_link.share_params(
            dd_base, shared_level=0, model_prob=model_prob, resume=False
        )

        np.testing.assert_allclose(
            dd_base.se_ttebd.mean.detach().cpu().numpy(), expected_mean, rtol=1e-10
        )
        np.testing.assert_allclose(
            dd_base.se_ttebd.stddev.detach().cpu().numpy(), expected_stddev, rtol=1e-10
        )

    def test_resume_skips_merge(self) -> None:
        """resume=True should skip stat merging."""
        dd_base = self._make_descriptor(GLOBAL_SEED)
        dd_link = self._make_descriptor(GLOBAL_SEED + 1)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.se_ttebd.stats = base_stats
        dd_link.se_ttebd.stats = link_stats

        mean0 = self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        stddev0 = 0.1 + np.abs(
            self.rng.normal(size=(self.ntypes, self.nnei, self.last_dim))
        )
        dd_base.se_ttebd.mean = torch.tensor(
            mean0, dtype=torch.float64, device=self.device
        )
        dd_base.se_ttebd.stddev = torch.tensor(
            stddev0, dtype=torch.float64, device=self.device
        )
        original_mean = dd_base.se_ttebd.mean.clone()

        dd_link.share_params(dd_base, shared_level=0, model_prob=0.6, resume=True)

        np.testing.assert_allclose(
            dd_base.se_ttebd.mean.detach().cpu().numpy(),
            original_mean.detach().cpu().numpy(),
        )


class TestStatMergeHybrid:
    """Test stat merging for hybrid descriptor (passes model_prob to sub-descriptors)."""

    rcut = 2.2
    rcut_smth = 0.4
    sel: ClassVar = [5, 2]

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.rng = np.random.default_rng(GLOBAL_SEED + 700)
        self.ntypes = 2

    def _make_descriptor(self, seed: int) -> DescrptHybrid:
        """Create a hybrid descriptor with se_e2_a (last_dim=4) + se_r (last_dim=1)."""
        dd = DescrptHybrid(
            list=[
                DescrptSeA(self.rcut, self.rcut_smth, self.sel, seed=seed),
                DescrptSeR(self.rcut, self.rcut_smth, self.sel, seed=seed + 10),
            ],
        ).to(self.device)
        return dd

    @pytest.mark.parametrize("resume", [False, True])
    def test_stat_merge_sub_descriptors(self, resume: bool) -> None:
        """A hybrid shares the radial and angular sub-descriptors independently."""
        base = self._make_descriptor(GLOBAL_SEED)
        link = self._make_descriptor(GLOBAL_SEED + 1)
        expected = []
        for block, other in zip(base.descrpt_list, link.descrpt_list, strict=True):
            last_dim = block.davg.shape[-1]
            block.stats = _make_stats(self.ntypes, last_dim, self.rng)
            other.stats = _make_stats(self.ntypes, last_dim, self.rng)
            mean = self.rng.normal(size=block.davg.shape)
            stddev = 0.1 + np.abs(self.rng.normal(size=block.dstd.shape))
            block.davg = torch.tensor(mean, device=self.device)
            block.dstd = torch.tensor(stddev, device=self.device)
            if resume:
                expected.append((mean, stddev))
            else:
                stats = _merge_stats(block.stats, other.stats, 0.6)
                expected.append(_compute_expected_buffers(block, stats, last_dim))

        link.share_params(base, shared_level=0, model_prob=0.6, resume=resume)

        for block, other, (mean, stddev) in zip(
            base.descrpt_list, link.descrpt_list, expected, strict=True
        ):
            assert block.davg is other.davg
            assert block.dstd is other.dstd
            np.testing.assert_allclose(
                block.davg.detach().cpu().numpy(), mean, rtol=1e-10
            )
            np.testing.assert_allclose(
                block.dstd.detach().cpu().numpy(), stddev, rtol=1e-10
            )


class TestMergeEnvStatUnit:
    """Unit tests for the merge_env_stat function directly."""

    rcut = 2.2
    rcut_smth = 0.4
    sel: ClassVar = [5, 2]

    def setup_method(self) -> None:
        self.device = env.DEVICE
        self.rng = np.random.default_rng(GLOBAL_SEED + 600)
        self.ntypes = 2
        self.nnei = sum(self.sel)
        self.last_dim = 4

    def test_merge_produces_correct_stats(self) -> None:
        """merge_env_stat should compute merged = base + link * model_prob."""
        dd_base = DescrptSeA(self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED).to(
            self.device
        )

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.stats = base_stats

        dd_link = DescrptSeA(
            self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED + 1
        ).to(self.device)
        dd_link.stats = link_stats

        model_prob = 0.3
        merge_env_stat(dd_base, dd_link, model_prob)

        for kk in base_stats:
            expected = base_stats[kk] + link_stats[kk] * model_prob
            assert abs(dd_base.stats[kk].number - expected.number) < 1e-10
            assert abs(dd_base.stats[kk].sum - expected.sum) < 1e-10
            assert abs(dd_base.stats[kk].squared_sum - expected.squared_sum) < 1e-10

    def test_chaining_three_models(self) -> None:
        """Every linked branch uses the cumulative statistics of all three tasks."""
        dd_base = DescrptSeA(self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED).to(
            self.device
        )
        dd_link1 = DescrptSeA(
            self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED + 1
        ).to(self.device)
        dd_link2 = DescrptSeA(
            self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED + 2
        ).to(self.device)

        stats_base = _make_stats(self.ntypes, self.last_dim, self.rng)
        stats_link1 = _make_stats(self.ntypes, self.last_dim, self.rng)
        stats_link2 = _make_stats(self.ntypes, self.last_dim, self.rng)

        dd_base.stats = stats_base
        dd_link1.stats = stats_link1
        dd_link2.stats = stats_link2

        prob1, prob2 = 0.5, 0.3

        dd_link1.share_params(dd_base, shared_level=0, model_prob=prob1)
        dd_link2.share_params(dd_base, shared_level=0, model_prob=prob2)

        for link in (dd_link1, dd_link2):
            assert link.davg is dd_base.davg
            assert link.dstd is dd_base.dstd

        for kk in stats_base:
            expected = (
                stats_base[kk] + stats_link1[kk] * prob1 + stats_link2[kk] * prob2
            )
            assert abs(dd_base.stats[kk].number - expected.number) < 1e-10
            assert abs(dd_base.stats[kk].sum - expected.sum) < 1e-10

    def test_set_davg_zero_respected(self) -> None:
        """When set_davg_zero=True, davg should remain zero after merging."""
        dd_base = DescrptSeA(
            self.rcut, self.rcut_smth, self.sel, seed=GLOBAL_SEED, set_davg_zero=True
        ).to(self.device)
        dd_link = DescrptSeA(
            self.rcut,
            self.rcut_smth,
            self.sel,
            seed=GLOBAL_SEED + 1,
            set_davg_zero=True,
        ).to(self.device)

        base_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        link_stats = _make_stats(self.ntypes, self.last_dim, self.rng)
        dd_base.stats = base_stats
        dd_link.stats = link_stats

        original_davg = dd_base.davg.clone()
        merge_env_stat(dd_base, dd_link, 0.6)

        # davg should stay zero
        np.testing.assert_allclose(
            dd_base.davg.detach().cpu().numpy(),
            original_davg.detach().cpu().numpy(),
        )
        # but dstd should be updated
        assert dd_base.stats is not base_stats  # stats dict replaced
