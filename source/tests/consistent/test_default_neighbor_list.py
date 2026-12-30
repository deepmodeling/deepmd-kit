# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare the cell list with a dense reference and verify device selection."""

import unittest
import unittest.mock as mock
from typing import (
    Any,
)

import array_api_compat
import numpy as np

import deepmd.dpmodel.neighbor.default as default_nlist
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)

from .common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
)

if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict as strict

if INSTALLED_PT_EXPT:
    import torch


def _random_system(
    *, nloc: int, dtype: Any = np.float64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create one reproducible triclinic frame for backend comparisons."""
    rng = np.random.default_rng(20260721)
    box = np.asarray(
        [[[9.0, 0.0, 0.0], [0.8, 8.5, 0.0], [0.3, 0.6, 9.5]]],
        dtype=dtype,
    )
    coord = np.matmul(rng.random((1, nloc, 3), dtype=dtype), box)
    atype = rng.integers(0, 2, size=(1, nloc), dtype=np.int64)
    return coord, atype, box


class _CellListTest:
    """Use a common geometry and pair exclusions across array types."""

    def _devices(self) -> list[Any]:
        """Return validated devices, including an accelerator when available."""
        return [None]

    def _arrays(
        self, coord: np.ndarray, atype: np.ndarray, device: Any
    ) -> tuple[Any, Any]:
        """Convert the shared NumPy case to one backend device under test."""
        raise NotImplementedError

    def _to_numpy(self, value: Any) -> np.ndarray:
        """Synchronize and convert one backend result for exact comparison."""
        return np.asarray(value)

    def test_cell_list_matches_dense(self) -> None:
        """Compare periodic and nonperiodic neighbors for the same geometry."""
        nloc = 24
        rcut = 3.2
        nsel = 32
        coord, atype, box = _random_system(nloc=nloc, dtype=np.float32)
        pair_excl = PairExcludeMask(2, [(0, 1)])
        for periodic in (False, True):
            if periodic:
                search_coord, search_atype, _ = default_nlist.extend_coord_with_ghosts(
                    coord,
                    atype,
                    box,
                    rcut,
                )
            else:
                search_coord = coord.reshape(1, -1)
                search_atype = atype
            reference = default_nlist.build_neighbor_list(
                search_coord,
                search_atype,
                nloc,
                rcut,
                [nsel],
                distinguish_types=False,
                pair_excl=pair_excl,
            )
            for device in self._devices():
                with self.subTest(periodic=periodic, device=str(device)):
                    device_coord, device_atype = self._arrays(
                        search_coord, search_atype, device
                    )
                    # Force shell compaction even for this small periodic frame.
                    with mock.patch.multiple(
                        default_nlist,
                        _NUMPY_CPU_PERIODIC_COMPACTION_THRESHOLD=0,
                        _TORCH_CPU_PERIODIC_COMPACTION_THRESHOLD=0,
                        _TORCH_CUDA_PERIODIC_COMPACTION_THRESHOLD=0,
                    ):
                        result = default_nlist._build_neighbor_list_cell(
                            device_coord,
                            device_atype,
                            nloc,
                            rcut,
                            nsel,
                            pair_excl=pair_excl,
                        )
                    self.assertTrue(array_api_compat.is_array_api_obj(result))
                    np.testing.assert_array_equal(self._to_numpy(result), reference)

    def test_virtual_outlier_does_not_expand_grid(self) -> None:
        """Virtual placeholder coordinates do not affect real-atom cells."""
        coord = np.asarray(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [1.0e12, -1.0e12, 1.0e12],
                ],
                [
                    [1.0e12, 0.0, 0.0],
                    [0.0, -1.0e12, 0.0],
                    [0.0, 0.0, 1.0e12],
                    [-1.0e12, 0.0, 0.0],
                ],
            ],
            dtype=np.float32,
        )
        atype = np.asarray([[0, 1, 0, -1], [-1, -1, -1, -1]], dtype=np.int64)
        reference = default_nlist.build_neighbor_list(
            coord,
            atype,
            nloc=4,
            rcut=1.0,
            sel=[8],
            distinguish_types=False,
        )
        for device in self._devices():
            with self.subTest(device=str(device)):
                device_coord, device_atype = self._arrays(coord, atype, device)
                result = default_nlist._build_neighbor_list_cell(
                    device_coord,
                    device_atype,
                    nloc=4,
                    rcut=1.0,
                    nsel=8,
                )
                np.testing.assert_array_equal(self._to_numpy(result), reference)


@unittest.skipUnless(INSTALLED_ARRAY_API_STRICT, "array_api_strict is not installed")
class TestArrayAPIStrictDefaultNeighborList(_CellListTest, unittest.TestCase):
    """Validate strict Array API execution and conservative public dispatch."""

    def _arrays(
        self, coord: np.ndarray, atype: np.ndarray, device: Any
    ) -> tuple[Any, Any]:
        return strict.asarray(coord), strict.asarray(atype)

    def test_unknown_array_namespace_uses_dense_path(self) -> None:
        """Unbenchmarked Array API namespaces do not inherit another threshold."""
        coord = strict.zeros((1, 1, 3), dtype=strict.float32)
        self.assertFalse(
            default_nlist._supports_cell_list(coord, 10**6, periodic=False)
        )


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestTorchDefaultNeighborList(_CellListTest, unittest.TestCase):
    """Validate PyTorch gradients, dispatch thresholds, and supported devices."""

    def _devices(self) -> list[Any]:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        return devices

    def _arrays(
        self, coord: np.ndarray, atype: np.ndarray, device: Any
    ) -> tuple[Any, Any]:
        return torch.as_tensor(coord, device=device), torch.as_tensor(
            atype, device=device
        )

    def _to_numpy(self, value: Any) -> np.ndarray:
        return value.detach().cpu().numpy()

    def test_torch_namespace_and_gradient(self) -> None:
        coord, atype, box = _random_system(nloc=32)
        coord_t = torch.tensor(coord, dtype=torch.float64, requires_grad=True)
        atype_t = torch.tensor(atype, dtype=torch.int64)
        box_t = torch.tensor(box, dtype=torch.float64)

        with mock.patch.multiple(
            default_nlist,
            _TORCH_CPU_PERIODIC_CELL_LIST_THRESHOLD=0,
        ):
            result = default_nlist.DefaultNeighborList().build(
                coord_t, atype_t, box_t, 3.2, [24, 24]
            )
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in result))
        result[0].sum().backward()
        self.assertIsNotNone(coord_t.grad)

    def test_torch_cpu_threshold(self) -> None:
        coord = torch.zeros((1, 1, 3), dtype=torch.float64)
        self.assertFalse(default_nlist._supports_cell_list(coord, 2047, periodic=False))
        self.assertTrue(default_nlist._supports_cell_list(coord, 2048, periodic=False))

    def test_torch_unvalidated_device_uses_dense_path(self) -> None:
        """Non-CPU/CUDA torch devices retain the conservative dense path."""
        coord = torch.zeros((1, 1, 3), dtype=torch.float64)
        with mock.patch.object(
            default_nlist.array_api_compat,
            "device",
            return_value=mock.Mock(type="mps"),
        ):
            self.assertFalse(
                default_nlist._supports_cell_list(coord, 10**6, periodic=False)
            )

    def test_torch_without_compiler_api_uses_compact_selection(self) -> None:
        """PyTorch variants without compiler state avoid dynamic row padding."""
        coord = torch.zeros((1, 1, 3), dtype=torch.float64)
        with mock.patch.object(torch, "compiler", None):
            self.assertFalse(default_nlist._supports_padded_selection(coord))


if __name__ == "__main__":
    unittest.main()
