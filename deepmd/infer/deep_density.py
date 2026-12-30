# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)

from .deep_eval import (
    DeepEval,
)

_DEFAULT_GRID_BATCH_SIZE = 4096


class DeepDensity(DeepEval):
    """Charge density evaluated on grid points.

    Parameters
    ----------
    model_file : Path
        The name of the frozen model file.
    *args : list
        Positional arguments.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    **kwargs : dict
        Keyword arguments.
    """

    @property
    def output_def(self) -> ModelOutputDef:
        """Request a scalar at each query point without force or virial outputs."""
        return ModelOutputDef(
            FittingOutputDef(
                [
                    OutputVariableDef(
                        "density",
                        [1],
                        reducible=False,
                        query=True,
                        r_differentiable=False,
                        c_differentiable=False,
                    ),
                ]
            )
        )

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        grid: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        grid_batch_size: int | None = _DEFAULT_GRID_BATCH_SIZE,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the density on grid points.

        Parameters
        ----------
        coords : np.ndarray
            The coordinates of the atoms, in shape (nframes, natoms, 3).
        cells : np.ndarray
            The cell vectors of the system, in shape (nframes, 9). If the system
            is not periodic, set it to None.
        atom_types : list[int] or np.ndarray
            The types of the atoms. If mixed_type is False, the shape is (natoms,);
            otherwise, the shape is (nframes, natoms).
        grid : np.ndarray
            Cartesian positions with shape (nframes, ngrid, 3), or (ngrid, 3)
            for a single frame.
        fparam : np.ndarray, optional
            The frame parameters, by default None.
        aparam : np.ndarray, optional
            Grid queries have no per-atom parameters. This must be None.
        mixed_type : bool, optional
            Whether the atom_types is mixed type, by default False.
        grid_batch_size : int or None, optional
            Maximum number of grid points evaluated in one model call. Grid
            chunks are concatenated in their original order. The default is
            4096; set to None to evaluate the full grid in one call.
        **kwargs : dict[str, Any]
            Keyword arguments. ``charge_spin`` (nframes, 2) is forwarded to
            models with charge spin embedding; when omitted, such models use
            their ``default_chg_spin`` if set.

        Returns
        -------
        density
            The density on the grid points, in shape (nframes, ngrid).
        """
        if aparam is not None:
            raise ValueError("Grid queries do not accept atomic parameters.")
        return self._eval_grid(
            coords,
            cells,
            atom_types,
            grid,
            fparam=fparam,
            mixed_type=mixed_type,
            grid_batch_size=grid_batch_size,
            **kwargs,
        )["density"]

    def _eval_grid(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        grid: np.ndarray,
        *,
        fparam: np.ndarray | None = None,
        mixed_type: bool = False,
        grid_batch_size: int | None = _DEFAULT_GRID_BATCH_SIZE,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Assemble density and any requested point mask in query order."""
        coords, cells, atom_types, fparam, _, nframes, _ = self._standard_input(
            coords, cells, atom_types, fparam, None, mixed_type
        )
        grid = self._standard_grid(grid, nframes)
        assert grid is not None
        if grid_batch_size is None:
            grid_batch_size = grid.shape[1]
        if grid_batch_size <= 0:
            raise ValueError("grid_batch_size must be positive or None")

        chunks: dict[str, list[np.ndarray]] = {}
        for start in range(0, grid.shape[1], grid_batch_size):
            points = grid[:, start : start + grid_batch_size]
            result = self.deep_eval.eval(
                coords, cells, atom_types, fparam=fparam, grid=points, **kwargs
            )
            for key, value in result.items():
                chunks.setdefault(key, []).append(value.reshape(points.shape[:2]))
        return {
            key: parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
            for key, parts in chunks.items()
        }


__all__ = ["DeepDensity"]
