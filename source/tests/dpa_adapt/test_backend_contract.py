# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check descriptor hooks, embedding fallback and a synthetic DPA-3 forward pass."""

from __future__ import (
    annotations,
)

import pytest

# Smallest possible DPA-3 descriptor config that get_model accepts.
_MINIMAL_DPA3_CONFIG = {
    "type_map": ["H", "O"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 16,
            "e_dim": 8,
            "a_dim": 4,
            "nlayers": 2,
            "e_rcut": 4.0,
            "e_rcut_smth": 3.5,
            "e_sel": 10,
            "a_rcut": 3.0,
            "a_rcut_smth": 2.5,
            "a_sel": 5,
            "axis_neuron": 2,
            "skip_stat": True,
            "a_compress_rate": 1,
            "a_compress_e_rate": 2,
            "a_compress_use_split": True,
            "update_angle": True,
            "smooth_edge_update": True,
            "use_dynamic_sel": True,
            "sel_reduce_factor": 10.0,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
            "n_multi_edge_message": 1,
            "optim_update": True,
            "use_exp_switch": True,
        },
        "activation_function": "silu",
        "precision": "float64",
        "use_tebd_bias": False,
        "concat_output_tebd": False,
        "exclude_types": [],
        "env_protection": 0.0,
        "trainable": True,
        "use_econf_tebd": False,
    },
    "fitting_net": {
        "type": "ener",
        "neuron": [16, 16],
        "activation_function": "tanh",
        "precision": "float64",
        "resnet_dt": True,
        "use_tebd_bias": False,
        "exclude_types": [],
        "numb_fparam": 0,
        "numb_aparam": 0,
    },
}


class _HookOwner:
    def __init__(self):
        self.flags = []
        self.eval_descriptor_list = [object()]

    def set_eval_descriptor_hook(self, enable):
        self.flags.append(enable)

    def eval_descriptor(self):
        return None


class _FakeWrapper:
    def __init__(self, inner):
        self.model = {"Default": inner}


class TestDescriptorHookResolution:
    def test_prefers_inner_model_hook(self):
        from dpa_adapt._backend import (
            _DescriptorExtraction,
        )

        inner = _HookOwner()
        inner.atomic_model = object()

        extractor = _DescriptorExtraction(_FakeWrapper(inner))
        extractor._enable_hook()
        extractor._disable_hook()

        assert extractor._descriptor_hook_model is inner
        assert inner.flags == [True, False]

    def test_falls_back_to_atomic_model_hook(self):
        from dpa_adapt._backend import (
            _DescriptorExtraction,
        )

        atomic = _HookOwner()
        inner = type("Inner", (), {"atomic_model": atomic})()

        extractor = _DescriptorExtraction(_FakeWrapper(inner))
        extractor._enable_hook()
        extractor._clear_accumulator()
        extractor._disable_hook()

        assert extractor._descriptor_hook_model is atomic
        assert atomic.flags == [True, False]
        assert atomic.eval_descriptor_list == []


class _FakeInnerWithEmbedding:
    """Inner model with forward_embedding() but no hook API (e.g. DPA3)."""

    def __init__(self, descriptor_tensor):
        self._descriptor = descriptor_tensor
        self.atomic_model = object()

    def forward_embedding(self, coord, atype, box):
        # Mirror the real forward_embedding contract: dict[str, torch.Tensor]
        # with keys ``descriptor``, ``atomic_feature``, ``structural_feature``.
        return {
            "descriptor": self._descriptor,
            "atomic_feature": None,
            "structural_feature": None,
        }


class TestForwardEmbeddingFallback:
    def test_run_forward_uses_forward_embedding(self):
        import sys
        from unittest.mock import (
            MagicMock,
        )

        if isinstance(sys.modules.get("torch"), MagicMock):
            pytest.skip("torch is mocked by another test")

        import torch

        from dpa_adapt._backend import (
            _DescriptorExtraction,
        )

        desc = torch.ones(1, 2, 16, dtype=torch.float64, requires_grad=True)
        inner = _FakeInnerWithEmbedding(desc)
        extractor = _DescriptorExtraction(_FakeWrapper(inner))

        coord = torch.zeros(1, 6, dtype=torch.float64, requires_grad=True)
        atype = torch.tensor([[0, 1]], dtype=torch.long)
        box = torch.eye(3, dtype=torch.float64).ravel().unsqueeze(0)

        assert extractor._descriptor_hook_model is None
        extractor._enable_hook()
        extractor._clear_accumulator()
        result = extractor._run_forward(coord, atype, box)
        extractor._disable_hook()

        torch.testing.assert_close(result, desc)
        assert not result.requires_grad


class TestBackendContract:
    def test_descriptor_extraction_chain(self) -> None:
        """Extract detached per-atom features from a synthetic DPA-3 model."""
        from dpa_adapt._backend import (
            _DescriptorExtraction,
            build_model_from_config,
        )

        try:
            import torch

            wrapper = build_model_from_config(_MINIMAL_DPA3_CONFIG)
        except (ImportError, OSError) as exc:
            pytest.skip(f"DeePMD PyTorch dependencies are unavailable: {exc}")

        assert "Default" in wrapper.model
        wrapper.cpu().eval()
        extractor = _DescriptorExtraction(wrapper)
        coords = torch.tensor(
            [[0.0, 0.0, 0.0, 1.5, 0.0, 0.0]], dtype=torch.float64, device="cpu"
        )
        atype = torch.tensor([[0, 1]], dtype=torch.long, device="cpu")
        box = 10 * torch.eye(3, dtype=torch.float64, device="cpu").reshape(1, 9)

        # Models with forward_embedding need no hook. The adapter chooses
        # the extraction path and checks coordinate gradients for both APIs.
        extractor._enable_hook()
        try:
            with torch.device("cpu"):
                with pytest.raises(RuntimeError, match="grad"):
                    extractor._run_forward(coords, atype, box)
                desc = extractor._run_forward(coords.requires_grad_(), atype, box)
        finally:
            extractor._disable_hook()

        n_dim = _MINIMAL_DPA3_CONFIG["descriptor"]["repflow"]["n_dim"]
        assert desc.shape == (1, 2, n_dim)
        assert not desc.requires_grad
        assert torch.isfinite(desc).all()


class TestBackendHelpers:
    """Unit-level checks for _backend utility functions."""

    def test_resolve_dp_command_keeps_symlinked_venv_scripts(
        self, tmp_path, monkeypatch
    ):
        import os
        import sys
        from pathlib import (
            Path,
        )

        from dpa_adapt._backend import (
            resolve_dp_command,
        )

        exe_name = "dp.exe" if os.name == "nt" else "dp"
        python_name = "python.exe" if os.name == "nt" else "python"

        real_bin = tmp_path / "real" / "bin"
        venv_bin = tmp_path / "venv" / "bin"
        real_bin.mkdir(parents=True)
        venv_bin.mkdir(parents=True)

        real_python = real_bin / python_name
        real_python.write_text("")
        symlink_python = venv_bin / python_name
        symlink_python.write_text("")

        wrong_dp = real_bin / exe_name
        wrong_dp.write_text("")
        expected_dp = venv_bin / exe_name
        expected_dp.write_text("")

        def _fake_resolve(self):
            if self == symlink_python:
                return real_python
            return self

        monkeypatch.setattr(Path, "resolve", _fake_resolve)
        monkeypatch.setattr(sys, "executable", os.fspath(symlink_python))
        monkeypatch.setattr(
            "sysconfig.get_path",
            lambda name: os.fspath(tmp_path / "other") if name == "scripts" else "",
        )
        monkeypatch.setattr("shutil.which", lambda name: None)

        assert resolve_dp_command() == os.fspath(expected_dp)

    def test_get_torch_device_returns_device(self):
        import sys
        from unittest.mock import (
            MagicMock,
        )

        if isinstance(sys.modules.get("torch"), MagicMock):
            pytest.skip("torch is mocked by another test")

        from dpa_adapt._backend import (
            get_torch_device,
        )

        device = get_torch_device()
        assert device.type in ("cpu", "cuda")

    def test_load_torch_file_roundtrip(self, tmp_path):
        import sys
        from unittest.mock import (
            MagicMock,
        )

        if isinstance(sys.modules.get("torch"), MagicMock):
            pytest.skip("torch is mocked by another test")

        import torch

        from dpa_adapt._backend import (
            load_torch_file,
        )

        path = str(tmp_path / "test.pt")
        data = {"key": "value", "n": 42}
        torch.save(data, path)
        loaded = load_torch_file(path)
        assert loaded == data
