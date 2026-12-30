# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for embedding extraction (descriptor, atomic and structural features)."""

import os
import shutil
import tempfile
import unittest
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)

import h5py
import numpy as np
import torch

from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.pt.infer.deep_eval import DeepEval as PTDeepEval
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt.utils import (
    env,
)


def _se_e2_a_params() -> dict:
    """Return a small standard ``se_e2_a`` energy model configuration."""
    return {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut_smth": 0.5,
            "rcut": 3.0,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "seed": 1,
        },
        "fitting_net": {
            "neuron": [8],
            "seed": 1,
        },
    }


def _randomize(model: torch.nn.Module, seed: int = 1234) -> None:
    """Fill parameters with small random values to expose masked paths."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn_like(param) * 0.1)


def _make_frame(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one deterministic 7-atom frame (coord, atype, box)."""
    coord = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.1, 0.3, 0.0],
                [0.2, 1.5, 0.4],
                [1.7, 1.2, 0.2],
                [2.3, 0.1, 1.0],
                [0.8, 2.2, 1.1],
                [2.6, 1.8, 1.5],
            ],
        ],
        device=device,
        dtype=torch.float32,
    )
    atype = torch.tensor([[0, 1, 0, 1, 0, 1, 0]], device=device, dtype=torch.int32)
    box = torch.tensor(
        [[8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0]],
        device=device,
        dtype=torch.float32,
    )
    return coord, atype, box


class TestEmbeddingDeepEvalAPI(unittest.TestCase):
    """Validate the ``DeepEval`` embedding API and the unsupported boundary."""

    def setUp(self) -> None:
        torch.manual_seed(2024)
        self.device = env.DEVICE
        self._tmp = tempfile.mkdtemp()
        coord, atype, box = _make_frame(self.device)
        self.coord_np = coord.cpu().numpy()
        self.cell_np = box.cpu().numpy()
        self.atype_np = atype[0].cpu().numpy()

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _save_checkpoint(self, model: torch.nn.Module, params: dict, name: str) -> str:
        path = os.path.join(self._tmp, name)
        wrapper = ModelWrapper(model, model_params=params)
        torch.save({"model": wrapper.state_dict()}, path)
        return path

    def test_standard_model_embedding(self) -> None:
        # Standard energy models reuse the base-class embedding path; the
        # descriptor and atomic feature flow through the same neighbor list as
        # the energy forward.
        params = _se_e2_a_params()
        model = get_model(params)
        _randomize(model)
        path = self._save_checkpoint(model, params, "se_e2_a.pt")

        dp = DeepPot(path)
        descriptor, atomic_feature, structural_feature = dp.eval_embedding(
            self.coord_np, self.cell_np, self.atype_np
        )

        natoms = int(self.atype_np.shape[0])
        self.assertEqual(descriptor.shape[:2], (1, natoms))
        self.assertEqual(atomic_feature.shape[:2], (1, natoms))
        self.assertEqual(structural_feature.shape, (1, atomic_feature.shape[2]))
        # Embeddings are returned as float32.
        self.assertEqual(descriptor.dtype, np.float32)
        self.assertEqual(atomic_feature.dtype, np.float32)
        self.assertEqual(structural_feature.dtype, np.float32)
        # The structural feature is the atom-sum of the atomic feature.
        np.testing.assert_allclose(
            structural_feature[0],
            atomic_feature[0].sum(axis=0),
            rtol=1e-4,
            atol=1e-5,
        )
        # eval_descriptor / eval_fitting_last_layer are thin wrappers that slice
        # the embedding output (independent forward passes match to round-off).
        np.testing.assert_allclose(
            dp.eval_descriptor(
                self.coord_np, self.cell_np, self.atype_np, dtype="fp32"
            ),
            descriptor,
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            dp.eval_fitting_last_layer(
                self.coord_np, self.cell_np, self.atype_np, dtype="fp32"
            ),
            atomic_feature,
            rtol=1e-10,
            atol=1e-12,
        )

    def test_standard_model_embedding_without_hidden_layers(self) -> None:
        params = _se_e2_a_params()
        params["fitting_net"]["neuron"] = []
        model = get_model(params)
        _randomize(model)
        path = self._save_checkpoint(model, params, "se_e2_a_no_hidden.pt")

        dp = DeepPot(path)
        descriptor, atomic_feature, structural_feature = dp.eval_embedding(
            self.coord_np, self.cell_np, self.atype_np
        )

        self.assertEqual(atomic_feature.shape, descriptor.shape)
        self.assertEqual(structural_feature.shape, (1, atomic_feature.shape[2]))
        self.assertEqual(atomic_feature.dtype, np.float32)

    def test_eval_embedding_dtype_fp64(self) -> None:
        params = _se_e2_a_params()
        model = get_model(params)
        path = self._save_checkpoint(model, params, "se_e2_a_fp64.pt")

        dp = DeepPot(path)
        descriptor, atomic_feature, structural_feature = dp.eval_embedding(
            self.coord_np, self.cell_np, self.atype_np, dtype="fp64"
        )

        self.assertEqual(descriptor.dtype, np.float64)
        self.assertEqual(atomic_feature.dtype, np.float64)
        self.assertEqual(structural_feature.dtype, np.float64)
        self.assertEqual(
            dp.eval_descriptor(
                self.coord_np, self.cell_np, self.atype_np, dtype="fp64"
            ).dtype,
            np.float64,
        )

    def test_backend_embedding_normalizes_parameter_shorthand_before_batching(
        self,
    ) -> None:
        """Shared fparam/aparam forms must survive one-frame auto batching."""
        params = _se_e2_a_params()
        params["fitting_net"]["numb_fparam"] = 2
        params["fitting_net"]["numb_aparam"] = 1
        model = get_model(params)
        _randomize(model)
        path = self._save_checkpoint(model, params, "se_e2_a_params.pt")

        natoms = int(self.atype_np.shape[0])
        coords = np.concatenate((self.coord_np, self.coord_np + 0.125), axis=0)
        cells = np.repeat(self.cell_np, 2, axis=0)
        cells[1, 0] += 0.25
        fparam_shared = np.array([0.25, -0.5], dtype=np.float64)
        fparam_full = np.repeat(fparam_shared[None, :], 2, axis=0)
        aparam_shared = np.linspace(0.1, 0.7, natoms, dtype=np.float64)[:, None]
        aparam_full = np.repeat(aparam_shared[None, :, :], 2, axis=0)

        def assert_method_matches_full(
            method_name: str,
            fparam: np.ndarray,
            aparam: np.ndarray,
            full_fparam: np.ndarray,
            full_aparam: np.ndarray,
        ) -> None:
            # A fresh batch budget of exactly natoms forces the shorthand call
            # to split the two frames even on GPU, where successful calls grow
            # the auto-batch size. The reference is intentionally unbatched.
            backend = DeepPot(path, auto_batch_size=natoms, no_jit=True).deep_eval
            self.assertIsInstance(backend, PTDeepEval)
            self.assertEqual(backend.auto_batch_size.current_batch_size, natoms)
            actual = getattr(backend, method_name)(
                coords,
                cells,
                self.atype_np,
                fparam=fparam,
                aparam=aparam,
            )

            reference_backend = DeepPot(
                path, auto_batch_size=False, no_jit=True
            ).deep_eval
            expected = getattr(reference_backend, method_name)(
                coords,
                cells,
                self.atype_np,
                fparam=full_fparam,
                aparam=full_aparam,
            )
            actual_values = actual if isinstance(actual, tuple) else (actual,)
            expected_values = expected if isinstance(expected, tuple) else (expected,)
            for actual_value, expected_value in zip(
                actual_values, expected_values, strict=True
            ):
                np.testing.assert_allclose(actual_value, expected_value)

        for method_name in (
            "eval_embedding",
            "eval_descriptor",
            "eval_fitting_last_layer",
        ):
            assert_method_matches_full(
                method_name,
                fparam_shared,
                aparam_shared,
                fparam_full,
                aparam_full,
            )

        scalar_aparam = np.array([0.35], dtype=np.float64)
        scalar_full = np.full((2, natoms, 1), scalar_aparam.item())
        assert_method_matches_full(
            "eval_embedding",
            fparam_shared,
            scalar_aparam,
            fparam_full,
            scalar_full,
        )

        # Distinct frame-major values ensure batching preserves the frame and
        # atom axes instead of merely producing a shape-compatible result.
        assert_method_matches_full(
            "eval_embedding",
            np.stack((fparam_shared, fparam_shared + 0.375)),
            np.stack((aparam_shared, aparam_shared + 0.2)),
            np.stack((fparam_shared, fparam_shared + 0.375)),
            np.stack((aparam_shared, aparam_shared + 0.2)),
        )

        # Each parameter must influence the fitting features at fixed geometry.
        backend = DeepPot(path, auto_batch_size=False, no_jit=True).deep_eval
        shared_params = {"fparam": fparam_shared, "aparam": aparam_shared}
        _, baseline, _ = backend.eval_embedding(
            self.coord_np, self.cell_np, self.atype_np, **shared_params
        )
        for parameter, value in shared_params.items():
            with self.subTest(parameter=parameter):
                changed_params = {**shared_params, parameter: value + 0.5}
                _, atomic_feature, _ = backend.eval_embedding(
                    self.coord_np, self.cell_np, self.atype_np, **changed_params
                )
                self.assertFalse(
                    np.allclose(baseline, atomic_feature),
                    msg=f"backend-direct atomic feature ignores {parameter}",
                )

    def test_legacy_frozen_model_uses_baked_in_hook(self) -> None:
        # Frozen ``.pth`` files predating ``forward_embedding`` still carry the
        # descriptor / fitting hooks baked into the TorchScript module. The
        # deprecated ``eval_descriptor`` / ``eval_fitting_last_layer`` must drive
        # those hooks instead of raising, so existing artifacts keep working.
        toggles: list[tuple[str, bool]] = []
        with torch.device("cpu"):
            desc = torch.arange(6, dtype=torch.float64).reshape(1, 2, 3)
            fit = torch.arange(8, dtype=torch.float64).reshape(1, 2, 4)

        class LegacyModel:
            def set_eval_descriptor_hook(self, enable: bool) -> None:
                toggles.append(("descriptor", enable))

            def eval_descriptor(self) -> torch.Tensor:
                return desc

            def set_eval_fitting_last_layer_hook(self, enable: bool) -> None:
                toggles.append(("fitting", enable))

            def eval_fitting_last_layer(self) -> torch.Tensor:
                return fit

        backend = object.__new__(PTDeepEval)
        backend.auto_batch_size = None
        backend.dp = SimpleNamespace(model={"Default": LegacyModel()})
        # The hook caches are populated by the (here mocked) forward pass.
        backend.eval = lambda *args, **kwargs: None

        np.testing.assert_array_equal(
            PTDeepEval.eval_descriptor(
                backend, self.coord_np, self.cell_np, self.atype_np
            ),
            desc.numpy(),
        )
        np.testing.assert_array_equal(
            PTDeepEval.eval_fitting_last_layer(
                backend, self.coord_np, self.cell_np, self.atype_np
            ),
            fit.numpy(),
        )
        # Each hook is enabled for the forward pass and disabled afterwards.
        self.assertEqual(
            toggles,
            [
                ("descriptor", True),
                ("descriptor", False),
                ("fitting", True),
                ("fitting", False),
            ],
        )


class TestEmbeddingEntrypoint(unittest.TestCase):
    """Validate frame order and conditioning in HDF5 embedding output."""

    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_embedding_writes_hdf5_from_datafile(self) -> None:
        import importlib

        embedding_module = importlib.import_module("deepmd.entrypoints.embedding")
        root = Path(self._tmp)
        systems = [root / name / "sys" for name in ("a", "b")]
        datafile = root / "systems.txt"
        datafile.write_text(f"{systems[0]}\n\n{systems[1]}\n")
        output = root / "embedding.hdf5"
        for system in systems:
            system.mkdir(parents=True)
            (system / "type.raw").write_text("1 0\n")
            (system / "nopbc").touch()
            for i in range(3):
                part = system / f"set.{i:03d}"
                part.mkdir()
                np.save(part / "coord.npy", np.full((1, 6), i, dtype=np.float64))
                if i != 1:
                    np.save(part / "fparam.npy", [[i + 1]])
                    np.save(part / "charge_spin.npy", [[i + 2, 1]])

        def features(
            coord: np.ndarray,
            box: np.ndarray | None,
            atype: np.ndarray,
            *,
            fparam: np.ndarray | None,
            charge_spin: np.ndarray | None,
            **kwargs: object,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            self.assertIsNone(box)
            np.testing.assert_array_equal(atype, [1, 0])
            self.assertEqual(kwargs["dtype"], "fp64")
            desc = coord.reshape(-1, 2, 3).astype(np.float64)
            feature = np.full((len(coord), 2, 2), -1.0)
            if fparam is not None:
                feature[:, :, 0] = fparam
            if charge_spin is not None:
                feature[:, :, 1] = charge_spin[:, :1]
            return desc, feature, feature.sum(axis=1)

        dp = unittest.mock.MagicMock()
        dp.__enter__.return_value = dp
        dp.get_type_map.return_value = ["A", "B"]
        dp.get_dim_fparam.return_value = 1
        dp.get_dim_aparam.return_value = 0
        dp.has_chg_spin_ebd.return_value = True
        dp.has_default_fparam.return_value = True
        dp.has_default_chg_spin.return_value = True
        dp.eval_embedding.side_effect = features

        with unittest.mock.patch.object(embedding_module, "DeepEval", return_value=dp):
            embedding_module.embedding(
                model="model.pt",
                system=".",
                datafile=str(datafile),
                output=str(output),
                dtype="fp64",
            )

        dp.__exit__.assert_called_once_with(None, None, None)
        self.assertEqual(dp.eval_embedding.call_count, 6)
        with h5py.File(output, "r") as h5file:
            self.assertEqual(set(h5file.keys()), {"sys", "sys_1"})
            for key, system in zip(("sys", "sys_1"), systems, strict=True):
                group = h5file[key]
                self.assertEqual(group.attrs["system"], str(system))
                self.assertEqual(group.attrs["nframes"], 3)
                self.assertEqual(group["descriptor"].dtype, np.float64)
                np.testing.assert_array_equal(group["descriptor"][:, 0, 0], [0, 1, 2])
                np.testing.assert_array_equal(group["atom_types"][:], [[1, 0]] * 3)
                np.testing.assert_array_equal(
                    group["atomic_feature"][:, 0], [[1, 2], [-1, -1], [3, 4]]
                )
                np.testing.assert_array_equal(
                    group["structural_feature"][:], [[2, 4], [-2, -2], [6, 8]]
                )


if __name__ == "__main__":
    unittest.main()
