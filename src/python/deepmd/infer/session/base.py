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
    Self,
)

import numpy as np

from deepmd.dpmodel.charge_state import (
    charge_state_values,
    validate_charge_states,
)
from deepmd.dpmodel.conditions import (
    frame_default_values,
)
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.files import (
    InputFile,
)
from deepmd.infer.frames import (
    standard_grid,
    standardize_fparam_aparam,
    standardize_geometry,
    standardize_spin,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

    import ase.neighborlist

    from deepmd.batch_size import (
        AutoBatchSize,
    )
    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
    )


class ModelInfo:
    """Read physical inputs and outputs directly from the selected head."""

    metadata: dict[str, Any]
    output_def: ModelOutputDef

    @property
    def _metadata(self) -> dict[str, Any]:
        """Internal read-only view of the session's active metadata record."""
        return self.metadata

    @property
    def output_kind(self) -> str:
        """Physical quantity of the selected head, independent of field names."""
        return self._metadata["output_kind"]

    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""
        return float(self._metadata["rcut"])

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        metadata = self._metadata
        if metadata["type_map"]:
            return len(metadata["type_map"])
        return int(metadata.get("ntypes", 0))

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return list(self._metadata["type_map"])

    def get_dim_fparam(self) -> int:
        """Return the width of frame parameters."""
        return int(self._metadata["dim_fparam"])

    def has_default_fparam(self) -> bool:
        """Whether the model supplies defaults for frame parameters."""
        return bool(self._metadata["has_default_fparam"])

    def get_dim_aparam(self) -> int:
        """Return the width of atomic parameters."""
        return int(self._metadata["dim_aparam"])

    def has_chg_spin_ebd(self) -> bool:
        """Whether the model uses charge and spin conditioning."""
        return bool(self._metadata["has_chg_spin_ebd"])

    def has_default_chg_spin(self) -> bool:
        """Whether the model supplies a default charge state."""
        return self._metadata["default_chg_spin"] is not None

    @property
    def requires_uniform_charge_spin(self) -> bool:
        """Whether the evaluation program uses one electronic state per call."""
        return "charge_state_constants" in self._metadata

    def get_dim_chg_spin(self) -> int:
        """Return the condition width, zero for absent or pre-folded states."""
        return int(self._metadata["dim_chg_spin"])

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return list(self._metadata["sel_type"])

    def get_numb_dos(self) -> int:
        """Return the number of DOS bins."""
        if self.output_kind != "dos":
            return 0
        return int(self.output_def["dos"].shape[0])

    def get_var_name(self) -> str:
        """Return the name of the fitted property."""
        name = self._metadata["var_name"]
        if name is None:
            raise NotImplementedError(
                "get_var_name is only available for property models."
            )
        return name

    def get_task_dim(self) -> int:
        """Return the dimension of the fitted property."""
        task_dim = self._metadata["task_dim"]
        if task_dim is None:
            raise NotImplementedError(
                "get_task_dim is only available for property models."
            )
        return int(task_dim)

    def get_intensive(self) -> bool:
        """Return whether the fitted property is intensive."""
        metadata = self._metadata
        if metadata["var_name"] is None:
            raise NotImplementedError(
                "get_intensive is only available for property models."
            )
        return bool(metadata["intensive"])

    @property
    def has_spin(self) -> bool:
        """Whether the model requires a spin vector for each atom."""
        return bool(self._metadata["is_spin"])

    @property
    def use_spin(self) -> list[bool]:
        """Return per-type spin flags, or an empty list for a nonmagnetic model."""
        return list(self._metadata.get("use_spin", ()))

    def get_ntypes_spin(self) -> int:
        """Spin vectors belong to atoms and require no separate input types."""
        return 0


class ModelEvaluator(ModelInfo, ABC):
    """Evaluate a loaded model with frame-major inputs and named outputs."""

    eager: bool = True
    _model: Any | None
    _model_exposed: bool = False
    model_path: str | None
    source_file: InputFile | None
    auto_batch_size: AutoBatchSize | None

    head: str | None

    def _bind_interface(
        self,
        params: dict[str, Any],
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None,
        *,
        hessian: bool = False,
    ) -> None:
        """Validate the head's neighbor input and prepare its public readouts."""
        self.source_file = InputFile(self.model_path) if self.model_path else None
        if neighbor_list is not None:
            if not self.metadata["bounded_neighbors"]:
                raise ValueError(
                    "neighbor_list cannot be used with a full neighborhood. "
                    "Omit neighbor_list to retain all neighbors within the cutoff."
                )
            if self.metadata["has_grid"]:
                raise ValueError(
                    "Grid queries do not accept an external neighbor_list."
                )
            if "graph_selection_limit" not in self.metadata:
                raise ValueError(
                    "This model uses complete molecules without local neighbors. "
                    "Omit neighbor_list."
                )
        self._default_charge_spin: np.ndarray | None = None
        if self.get_dim_chg_spin():
            self._bind_charge_default(self.metadata["default_chg_spin"])
        task = params.get("task")
        self.head = task if isinstance(task, str) and task else None
        self.graph_outputs = self.output_def.translated(
            self.output_kind, hessian=hessian
        )
        self._available_outputs = self._supported_outputs()
        self.returns_hessian_by_default = self.supports_hessian and any(
            field.r_hessian for field in self.output_def.def_outp.values()
        )
        self._atomic_keys = tuple(
            key
            for key, field in self.graph_outputs.items()
            if self.returns_hessian_by_default
            or field.category != OutputVariableCategory.DERV_R_DERV_R
        )
        self._default_keys = tuple(
            key
            for key in self._atomic_keys
            if self.graph_outputs[key].is_frame_output()
        )
        self._default_keys_without_virial = tuple(
            key
            for key in self._default_keys
            if self.graph_outputs[key].category != OutputVariableCategory.DERV_C_REDU
        )
        # Explicit readouts from simulation clients can match the ordered
        # default requests. Only fully supported tuples bypass validation.
        self._standard_requests = frozenset(
            keys
            for keys in (
                self._atomic_keys,
                self._default_keys,
                self._default_keys_without_virial,
            )
            if self._available_outputs.issuperset(keys)
        )

    @property
    def available_outputs(self) -> frozenset[str]:
        """Public output names that this session actually computes."""
        return self._available_outputs

    def _supported_outputs(self) -> frozenset[str]:
        """Resolve the subset of public fields backed by this session."""
        exported = self.metadata.get("output_keys")
        keys = (
            set(self.graph_outputs).intersection(exported)
            if exported is not None
            else set(self.graph_outputs)
        )
        if not self.metadata.get("do_atomic_virial", True):
            keys = {
                key
                for key in keys
                if self.graph_outputs[key].category != OutputVariableCategory.DERV_C
            }
        return frozenset(keys)

    def _requests_atomic_virial(self, keys: tuple[str, ...]) -> bool:
        """Whether a requested field resolves the cell derivative by atom."""
        return any(
            self.graph_outputs[key].category == OutputVariableCategory.DERV_C
            for key in keys
        )

    def _check_schema_names(self, names: tuple[str, ...]) -> None:
        """Verify that every requested name belongs to this head's public schema."""
        if self.output_kind == "ener" and "hessian" in names:
            self._check_hessian()
        unknown = [key for key in names if key not in self.graph_outputs]
        if unknown:
            raise ValueError(
                f"Unknown outputs {unknown} for {self.output_kind}. "
                f"Available outputs are {tuple(self.graph_outputs)}."
            )

    def _unavailable_outputs_error(
        self, missing: tuple[str, ...]
    ) -> NotImplementedError:
        """Describe why requested outputs are unavailable in this session."""
        if (
            not self.metadata.get("do_atomic_virial", True)
            and self._requests_atomic_virial(missing)
            and all(
                self.graph_outputs[key].category == OutputVariableCategory.DERV_C
                for key in missing
            )
        ):
            return NotImplementedError(
                "This program was exported without atomic virials. "
                "Use a checkpoint or export a program with atomic virials."
            )
        names = ", ".join(missing)
        available = ", ".join(
            key for key in self.graph_outputs if key in self._available_outputs
        )
        return NotImplementedError(
            f"This model session does not provide {names}. "
            f"Available outputs are ({available}). "
            "Use a checkpoint or exported program with the required outputs."
        )

    def _validate_request(self, keys: tuple[str, ...], *, explicit: bool) -> None:
        """Validate the expanded outputs of one request against capabilities."""
        if not self._available_outputs.issuperset(keys):
            missing = tuple(
                dict.fromkeys(key for key in keys if key not in self._available_outputs)
            )
            raise self._unavailable_outputs_error(missing)

    def require_outputs(self, outputs: str | Iterable[str]) -> None:
        """Check the requested names against the selected head and loaded program."""
        names = (outputs,) if isinstance(outputs, str) else tuple(outputs)
        self._check_schema_names(names)
        self._validate_request(names, explicit=True)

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
            if names in self._standard_requests:
                return names
            self._check_schema_names(names)
            # Equivalent requests share one graph and replay layout.
            keys = (
                names
                if len(names) == 1
                else tuple(key for key in self.graph_outputs if key in names)
            )
        else:
            if atomic:
                keys = self._atomic_keys
            elif request_virial:
                keys = self._default_keys
            else:
                keys = self._default_keys_without_virial
            if hessian and not self.returns_hessian_by_default:
                self._check_hessian()
                keys = (*keys, "hessian")
            if keys in self._standard_requests:
                return keys
        self._validate_request(keys, explicit=output is not None)
        return keys

    def _check_hessian(self) -> None:
        if not self.supports_hessian:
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
            if value is None and key in self._available_outputs:
                raise RuntimeError(
                    f"The model did not return the requested output {key!r}."
                )
            shape = field.inference_shape(nframes, natoms, ngrid)
            if self.output_kind == "polar" and len(field.shape) == 2:
                shape[-2:] = [field.size]
            # Implicit NumPy derivative outputs retain their documented placeholders.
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

    def _bind_charge_default(self, state: list[float] | None) -> None:
        """Snapshot the explicit input independently of mutable descriptor defaults."""
        self._default_charge_spin = (
            validate_charge_states(state, nframes=1, width=self.get_dim_chg_spin())
            if state is not None
            else None
        )
        self.metadata["default_chg_spin"] = (
            self._default_charge_spin[0].tolist()
            if self._default_charge_spin is not None
            else None
        )
        self.metadata["has_default_chg_spin"] = state is not None

    def current_metadata(self) -> dict[str, Any]:
        """Read the current physical defaults under the session's fixed layout."""
        model = self._model
        metadata = self.metadata
        if not self._model_exposed or model is None:
            return metadata
        if model.get_type_map() != metadata["type_map"]:
            raise ValueError("The type map changed. Open a new inference session.")
        if "pair_exclude_types" in metadata:
            pairs = model.atomic_model.get_pair_exclude_types()
            if [list(pair) for pair in pairs] != metadata["pair_exclude_types"]:
                raise ValueError(
                    "The pair exclusions changed. Open a new inference session."
                )
        if not self.eager:
            return metadata
        if metadata["has_chg_spin_ebd"]:
            state = frame_default_values(model.get_default_chg_spin())
            if state is not None:
                state = charge_state_values(state).reshape(-1).tolist()
            if state != metadata["default_chg_spin"]:
                if metadata["dim_chg_spin"]:
                    self._bind_charge_default(state)
                else:
                    metadata["default_chg_spin"] = (
                        validate_charge_states(state, nframes=1)[0].tolist()
                        if state is not None
                        else None
                    )
                    metadata["has_default_chg_spin"] = state is not None
        if metadata["dim_fparam"]:
            default = frame_default_values(model.get_default_fparam())
            if default != metadata["default_fparam"]:
                metadata["default_fparam"] = default
                metadata["has_default_fparam"] = default is not None
        return metadata

    def _batch_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        *,
        descriptor_only: bool = False,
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
        self.current_metadata()
        positions, cells, types = standardize_geometry(
            coords,
            cells,
            atom_types,
            self.get_ntypes() - int(self.metadata["has_grid"]),
        )
        nframes, natoms = positions.shape[:2]
        dim_fparam = self.get_dim_fparam()
        dim_aparam = self.get_dim_aparam()
        if not descriptor_only or self.metadata["bounded_neighbors"]:
            if dim_fparam and fparam is None and not self.has_default_fparam():
                raise ValueError(
                    f"fparam is required for this model (dim_fparam={dim_fparam})."
                )
            if dim_aparam and aparam is None:
                raise ValueError(
                    f"aparam is required for this model (dim_aparam={dim_aparam})."
                )
        fparam, aparam = standardize_fparam_aparam(
            fparam, aparam, nframes, natoms, dim_fparam, dim_aparam
        )
        return positions, cells, types, fparam, aparam, nframes, natoms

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
        grid_batch_size: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Bind frame axes and conditions once before splitting points and frames."""
        if grid is not None:
            from deepmd.dpmodel.atomic_model.geometry import (
                validate_grid_inputs,
            )

            validate_grid_inputs(grid, aparam)
        coords, cells, atom_types, fparam, aparam, nframes, natoms = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        keys = self._request_keys(atomic, output, request_virial, hessian)
        grid = standard_grid(grid, nframes, required=self.metadata["has_grid"])
        spin = standardize_spin(spin, nframes, natoms, required=self.has_spin)
        charge_spin = self.prepare_charge_spin(nframes, charge_spin)

        def evaluate(points: np.ndarray | None) -> dict[str, np.ndarray]:
            width = natoms if points is None else natoms + points.shape[1]
            return self._eval_func(self._eval_model, nframes, width)(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                keys,
                charge_spin=charge_spin,
                spin=spin,
                grid=points,
            )

        if grid is None or grid_batch_size is None:
            return evaluate(grid)
        if grid_batch_size <= 0:
            raise ValueError("grid_batch_size must be positive or None")
        starts = range(0, grid.shape[1], grid_batch_size)
        if len(starts) == 1:
            return evaluate(grid)

        # Each block restores its frame axes independently, including a shorter
        # final block that can fit more frames per evaluation.
        outputs: dict[str, np.ndarray] = {}
        for start in starts:
            points = slice(start, start + grid_batch_size)
            for key, values in evaluate(grid[:, points]).items():
                if start == 0:
                    shape = (nframes, grid.shape[1], *values.shape[2:])
                    outputs[key] = np.empty(shape, dtype=values.dtype)
                outputs[key][:, points] = values
        return outputs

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
        *,
        charge_spin: np.ndarray | None,
        spin: np.ndarray | None,
        grid: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Evaluate one batch and restore the public output axes."""

    @property
    def supports_hessian(self) -> bool:
        """Whether a request for the energy Hessian can be satisfied."""
        return self.output_kind == "ener" and "hessian" in self._available_outputs

    @abstractmethod
    def get_model_def_script(self) -> dict:
        """Return the recorded model definition."""

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        dtype: str = "fp32",
        *,
        output: str = "all",
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Return selected features for a batch of frames."""
        raise NotImplementedError(
            "This backend does not support feature extraction. "
            "Load a PyTorch model, checkpoint or archive with the model weights."
        )

    def eval_typeebd(self) -> np.ndarray:
        """Return learned features for each atom type."""
        raise NotImplementedError(
            "This backend does not support type embeddings. "
            "Load a PyTorch model, checkpoint or archive with the model weights."
        )

    def get_model_size(self) -> dict:
        """Get model parameter count."""
        raise NotImplementedError(
            "This backend does not support parameter counts. "
            "Load a PyTorch model, checkpoint or archive with the model weights."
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
