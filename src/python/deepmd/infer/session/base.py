# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared metadata, requests and frame batching for loaded models."""

from __future__ import (
    annotations,
)

import math
from abc import (
    ABC,
    abstractmethod,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.infer.graph.frames import (
    count_atoms_frames,
    standard_grid,
    standardize_fparam_aparam,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from typing_extensions import (
        Self,
    )

    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
    )
    from deepmd.execution.runtime.budget import (
        AutoBatchSize,
    )


class ModelInfo:
    """Read physical inputs and outputs directly from the selected head."""

    metadata: dict[str, Any]
    output_def: ModelOutputDef

    @property
    def output_kind(self) -> str:
        """Physical quantity of the selected head, independent of field names."""
        return self.metadata["output_kind"]

    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""
        return float(self.metadata["rcut"])

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        if self.metadata["type_map"]:
            return len(self.metadata["type_map"])
        return int(self.metadata.get("ntypes", 0))

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return list(self.metadata["type_map"])

    def get_dim_fparam(self) -> int:
        """Return the width of frame parameters."""
        return int(self.metadata["dim_fparam"])

    def has_default_fparam(self) -> bool:
        """Whether the model supplies defaults for frame parameters."""
        return bool(self.metadata["has_default_fparam"])

    def get_dim_aparam(self) -> int:
        """Return the width of atomic parameters."""
        return int(self.metadata["dim_aparam"])

    def has_chg_spin_ebd(self) -> bool:
        """Whether the model uses charge and spin conditioning."""
        return bool(self.metadata["has_chg_spin_ebd"])

    def has_default_chg_spin(self) -> bool:
        """Whether the model supplies a default charge state."""
        return self.metadata["default_chg_spin"] is not None

    def get_dim_chg_spin(self) -> int:
        """Return the condition width, zero for absent or pre-folded states."""
        return int(self.metadata["dim_chg_spin"])

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return list(self.metadata["sel_type"])

    def get_numb_dos(self) -> int:
        """Return the number of DOS bins."""
        if self.output_kind != "dos":
            return 0
        return int(self.output_def["dos"].shape[0])

    def get_var_name(self) -> str:
        """Return the name of the fitted property."""
        name = self.metadata["var_name"]
        if name is None:
            raise NotImplementedError(
                "get_var_name is only available for property models."
            )
        return name

    def get_task_dim(self) -> int:
        """Return the dimension of the fitted property."""
        if self.metadata["task_dim"] is None:
            raise NotImplementedError(
                "get_task_dim is only available for property models."
            )
        return int(self.metadata["task_dim"])

    def get_intensive(self) -> bool:
        """Return whether the fitted property is intensive."""
        if self.metadata["var_name"] is None:
            raise NotImplementedError(
                "get_intensive is only available for property models."
            )
        return bool(self.metadata["intensive"])

    def get_ntypes_spin(self) -> int:
        """Spin vectors belong to atoms and require no separate input types."""
        return 0


class ModelEvaluator(ModelInfo, ABC):
    """Evaluate a loaded model with frame-major inputs and named outputs."""

    model_path: str | None
    auto_batch_size: AutoBatchSize | None

    def _bind_interface(self) -> None:
        """Prepare the selected head's public fields and common frame requests."""
        self._is_spin = bool(self.metadata["is_spin"])
        self._has_hessian = any(
            field.r_hessian for field in self.output_def.def_outp.get_data().values()
        )
        self.graph_outputs = self.output_def.translated(
            self.output_kind, hessian=self.get_supports_hessian()
        )
        self._atomic_keys = tuple(
            key
            for key, field in self.graph_outputs.items()
            if self._has_hessian
            or field.category != OutputVariableCategory.DERV_R_DERV_R
        )
        self._frame_keys = tuple(
            key
            for key in self._atomic_keys
            if self.graph_outputs[key].is_frame_output()
        )
        self._without_virial = tuple(
            key
            for key in self._frame_keys
            if self.graph_outputs[key].category != OutputVariableCategory.DERV_C_REDU
        )

    def _request_keys(
        self,
        atomic: bool,
        output: str | tuple[str, ...] | None,
        request_virial: bool,
        hessian: bool,
    ) -> tuple[str, ...]:
        """Resolve one readout or a standard set before any graph is built."""
        if output is not None:
            if hessian:
                raise ValueError(
                    "Include 'hessian' in output or omit the explicit output names."
                )
            names = (output,) if isinstance(output, str) else tuple(output)
            if not names:
                raise ValueError("Select at least one model output.")
            if self.output_kind == "ener" and "hessian" in names:
                self._check_hessian()
            unknown = [key for key in names if key not in self.graph_outputs]
            if unknown:
                raise ValueError(
                    f"Unknown outputs {unknown} for {self.output_kind}. "
                    f"Available outputs are {tuple(self.graph_outputs)}."
                )
            if not self.metadata.get("do_atomic_virial", True) and any(
                self.graph_outputs[name].category == OutputVariableCategory.DERV_C
                for name in names
            ):
                raise NotImplementedError(
                    "This program was exported without atomic virials. "
                    "Use a checkpoint or export a program with atomic virials."
                )
            if len(names) == 1:
                return names
            # Equivalent requests share one graph and replay layout.
            return tuple(key for key in self.graph_outputs if key in names)
        keys = (
            self._atomic_keys
            if atomic
            else (self._frame_keys if request_virial else self._without_virial)
        )
        if hessian and not self.get_has_hessian():
            self._check_hessian()
            return (*keys, "hessian")
        return keys

    def _check_hessian(self) -> None:
        if not self.get_supports_hessian():
            raise NotImplementedError(
                "This model does not support a coordinate Hessian. "
                "Use a differentiable energy checkpoint or a model "
                "with a Hessian output."
            )

    @staticmethod
    def _output_array(value: Any) -> np.ndarray:
        """Materialize one requested prediction as a host array."""
        return np.asarray(value)

    def _collect_outputs(
        self,
        result: dict,
        keys: tuple[str, ...],
        nframes: int,
        natoms: int,
        *,
        ngrid: int = 0,
    ) -> dict[str, np.ndarray]:
        """Restore public axes once, before concatenating independent batches."""
        outputs = {}
        for key in keys:
            value = result.get(key)
            field = self.graph_outputs[key]
            if value is None and field.category == OutputVariableCategory.DERV_R_DERV_R:
                raise RuntimeError(
                    "The energy model did not return the requested Hessian."
                )
            shape = field.inference_shape(nframes, natoms, ngrid)
            if self.output_kind == "polar" and len(field.shape) == 2:
                shape[-2:] = [field.size]
            # The NumPy reference and some exports omit individual derivatives.
            array = (
                np.full(shape, np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                if value is None
                else self._output_array(value).reshape(shape)
            )
            if (
                field.category
                in (
                    OutputVariableCategory.DERV_R,
                    OutputVariableCategory.DERV_C,
                )
                and len(field.shape) > 1
            ):
                # Tensor derivatives expose components before the atom axis.
                array = np.moveaxis(array, 1, -2).reshape(
                    nframes, math.prod(field.shape[:-1]), natoms, field.shape[-1]
                )
            outputs[key] = array
        return outputs

    def _batch_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        int,
        int,
    ]:
        """Bind every frame axis before batching, preserving coordinate precision."""
        types = np.asarray(atom_types, dtype=np.int32, order="C")
        positions = np.asarray(coords, order="C")
        natoms, nframes = count_atoms_frames(positions, types)
        positions = positions.reshape(nframes, natoms, 3)
        if types.shape == (1, natoms):
            types = types[0]
        if types.shape not in ((natoms,), (nframes, natoms)):
            raise ValueError(
                f"Expected one shared type row or {nframes} rows with {natoms} "
                f"atom types, got shape {types.shape}."
            )
        if cells is not None:
            cells = np.asarray(cells, order="C").reshape(nframes, 3, 3)
        fparam, aparam = standardize_fparam_aparam(
            fparam,
            aparam,
            nframes,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
        )
        return positions, cells, types, fparam, aparam, nframes, natoms

    def _spin_input(
        self, spin: np.ndarray | None, nframes: int, natoms: int
    ) -> np.ndarray | None:
        """Restore the frame axis of flattened magnetic moments before batching."""
        if spin is None:
            if self._is_spin:
                raise ValueError("spin must be provided when evaluating a spin model")
            return None
        if not self._is_spin:
            raise ValueError("This model does not accept spin vectors.")
        spin = np.ascontiguousarray(spin)
        expected = nframes * natoms * 3
        if spin.size != expected:
            raise ValueError(
                f"spin must contain exactly {expected} values for {nframes} "
                f"frame(s) and {natoms} atom(s), but received {spin.size}"
            )
        return spin.reshape(nframes, natoms, 3)

    def _eval_func(self, inner_func: Callable, numb_test: int, natoms: int) -> Callable:
        """Adapt one batch to an automatically sized frame sequence."""
        if self.auto_batch_size is None:
            return inner_func
        return partial(self.auto_batch_size.execute_all, inner_func, numb_test, natoms)

    @abstractmethod
    def close(self) -> None:
        """Release model weights and execution resources held by the session."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        atomic: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        hessian: bool = False,
        *,
        output: str | tuple[str, ...] | None = None,
        request_virial: bool = True,
        grid: np.ndarray | None = None,
        spin: np.ndarray | None = None,
        _input_versions: tuple[object | None, object | None] | None = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Resolve all frame axes and conditions before automatic batch selection."""
        coords, cells, atom_types, fparam, aparam, nframes, natoms = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        keys = self._request_keys(atomic, output, request_virial, hessian)
        grid = standard_grid(grid, nframes, required=self.metadata["has_grid"])
        spin = self._spin_input(spin, nframes, natoms)
        charge_spin = self.prepare_charge_spin(nframes, charge_spin)

        options = {}
        if grid is not None:
            options["grid"] = grid
        if spin is not None:
            options["spin"] = spin
        if charge_spin is not None:
            options["charge_spin"] = charge_spin
        if _input_versions is not None:
            options["versions"] = _input_versions

        width = natoms if grid is None else natoms + grid.shape[1]
        return self._eval_func(self._eval_model, nframes, width)(
            coords, cells, atom_types, fparam, aparam, keys, **options
        )

    @abstractmethod
    def prepare_charge_spin(
        self, nframes: int, charge_spin: np.ndarray | None
    ) -> np.ndarray | None:
        """Bind a model condition and return explicit frame inputs when required."""

    @abstractmethod
    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        keys: tuple[str, ...],
        **options: Any,
    ) -> dict[str, np.ndarray]:
        """Evaluate one batch and restore the public output axes."""

    def get_has_spin(self) -> bool:
        """Check if the model has spin atom types."""
        return self._is_spin

    def get_use_spin(self) -> list[bool]:
        """Return one spin flag per element for a magnetic model."""
        return list(self.metadata.get("use_spin", ()))

    def get_has_hessian(self) -> bool:
        """Whether the model returns the energy Hessian by default."""
        return self._has_hessian

    def get_supports_hessian(self) -> bool:
        """Whether a request for the energy Hessian can be satisfied."""
        return self.get_has_hessian()

    @abstractmethod
    def get_model_def_script(self) -> dict:
        """Return the recorded model definition."""

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Return selected features for a batch of frames."""
        raise NotImplementedError(
            "NumPy reference models do not provide feature extraction. "
            "Use a .pt checkpoint or a .pt2 or .pte archive with model weights."
        )

    def eval_typeebd(self) -> np.ndarray:
        """Return learned features for each atom type."""
        raise NotImplementedError(
            "NumPy reference models do not provide type embeddings. "
            "Use a .pt checkpoint or a .pt2 or .pte archive with model weights."
        )

    def get_model_size(self) -> dict:
        """Get model parameter count."""
        raise NotImplementedError(
            "NumPy reference models do not provide parameter counts. "
            "Use a .pt checkpoint or a .pt2 or .pte archive with model weights."
        )

    @abstractmethod
    def get_observed_types(self) -> dict:
        """Return the elements observed during data statistics."""

    @abstractmethod
    def get_model(self) -> Any:
        """Return the model object used for evaluation."""

    @abstractmethod
    def serialize(self) -> dict[str, Any]:
        """Return the selected model tree and its trained weights."""
