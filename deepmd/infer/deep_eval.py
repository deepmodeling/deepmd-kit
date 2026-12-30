# SPDX-License-Identifier: LGPL-3.0-or-later
import sys
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from functools import (
    cached_property,
    partial,
)
from os import (
    PathLike,
    fspath,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np
from typing_extensions import (
    Self,
)

from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.execution.batch_size import (
    AutoBatchSize,
)
from deepmd.export.reader import (
    is_portable_model,
)
from deepmd.pretrained.registry import (
    resolve_model_source,
)

if TYPE_CHECKING:
    import ase.neighborlist
    import torch

    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.spin_model import (
        SpinModel,
    )
    from deepmd.infer.session import (
        InferenceSession,
    )

    _ModelSource = (
        str | PathLike[str] | BaseModel | SpinModel | torch.nn.Module | dict[str, Any]
    )


def _standardize_fparam_aparam(
    fparam: np.ndarray | list | None,
    aparam: np.ndarray | list | None,
    nframes: int,
    natoms: int,
    dim_fparam: int,
    dim_aparam: int,
    *,
    copy_shared: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Normalize documented parameter shorthand to frame-major arrays.

    This normalization must happen before automatic batching. In particular,
    an ``(natoms, dim_aparam)`` shared atomic parameter has an atom axis first;
    a batcher would otherwise mistake that axis for frames and slice it.

    Parameters
    ----------
    fparam : np.ndarray or list or None
        Frame parameters in full ``(nframes, dim_fparam)`` form or shared
        ``(dim_fparam,)`` shorthand.
    aparam : np.ndarray or list or None
        Atomic parameters in full ``(nframes, natoms, dim_aparam)`` form,
        shared-per-atom ``(natoms, dim_aparam)`` shorthand, or shared-for-all
        ``(dim_aparam,)`` shorthand.
    nframes : int
        Number of input frames.
    natoms : int
        Number of atoms in each frame.
    dim_fparam : int
        Number of frame-parameter components.
    dim_aparam : int
        Number of atomic-parameter components.
    copy_shared : bool, default: True
        Materialize shared inputs as writable arrays. If False, return
        read-only broadcast views so the evaluator can slice batches
        without allocating the shared parameters for the whole trajectory.

    Returns
    -------
    normalized_fparam : np.ndarray or None
        Frame parameters with shape ``(nframes, dim_fparam)`` when provided.
    normalized_aparam : np.ndarray or None
        Atomic parameters with shape ``(nframes, natoms, dim_aparam)`` when
        provided.
    """
    if fparam is not None:
        fparam = np.asarray(fparam)
        if fparam.size == nframes * dim_fparam:
            fparam = fparam.reshape(nframes, dim_fparam)
        elif fparam.size == dim_fparam:
            fparam = np.broadcast_to(
                fparam.reshape(1, dim_fparam), (nframes, dim_fparam)
            )
            if copy_shared:
                fparam = fparam.copy()
        else:
            raise RuntimeError(
                "got wrong size of frame param, should be either "
                f"{nframes} x {dim_fparam} or {dim_fparam}"
            )
    if aparam is not None:
        aparam = np.asarray(aparam)
        if aparam.size == nframes * natoms * dim_aparam:
            aparam = aparam.reshape(nframes, natoms, dim_aparam)
        elif aparam.size == natoms * dim_aparam:
            aparam = np.broadcast_to(
                aparam.reshape(1, natoms, dim_aparam), (nframes, natoms, dim_aparam)
            )
            if copy_shared:
                aparam = aparam.copy()
        elif aparam.size == dim_aparam:
            aparam = np.broadcast_to(
                aparam.reshape(1, 1, dim_aparam), (nframes, natoms, dim_aparam)
            )
            if copy_shared:
                aparam = aparam.copy()
        else:
            raise RuntimeError(
                "got wrong size of atomic param, should be either "
                f"{nframes} x {natoms} x {dim_aparam} or "
                f"{natoms} x {dim_aparam} or {dim_aparam}"
            )
    return fparam, aparam


class _InputLayout:
    """Share the frame and site axes of public and model inputs."""

    @staticmethod
    def _standard_grid(
        grid: np.ndarray | None,
        nframes: int,
        *,
        required: bool = True,
    ) -> np.ndarray | None:
        """Give grid points an explicit frame axis before slicing into batches."""
        if grid is None:
            if required:
                raise ValueError("This model requires grid coordinates for each frame.")
            return None
        if not required:
            raise ValueError("This model does not accept grid coordinates.")
        grid = np.asarray(grid)
        if grid.ndim == 2:
            if nframes != 1:
                raise ValueError(
                    f"grid of shape {grid.shape} is ambiguous for {nframes} "
                    "frames; pass grid with shape (nframes, ngrid, 3)"
                )
            grid = grid[None, ...]
        if grid.ndim != 3 or grid.shape[-1] != 3:
            raise ValueError(
                f"grid must have shape (nframes, ngrid, 3), got {grid.shape}"
            )
        if grid.shape[0] != nframes:
            raise ValueError(f"grid has {grid.shape[0]} frames but coord has {nframes}")
        if grid.shape[1] == 0:
            raise ValueError("grid must contain at least one point per frame")
        return grid

    @staticmethod
    def _get_natoms_and_nframes(
        coords: np.ndarray,
        atom_types: np.ndarray | list[int],
    ) -> tuple[int, int]:
        """Count sites and frames without materializing a coordinate matrix."""
        natoms = np.asarray(atom_types).shape[-1]
        if natoms == 0:
            if coords.size:
                raise ValueError("Nonempty coordinates require atom types")
            frames = coords.shape[0]
        else:
            frames, remainder = divmod(coords.size, 3 * natoms)
            if remainder:
                raise ValueError(
                    f"Cannot reshape {coords.size} coordinates for {natoms} atoms"
                )
        if frames == 0:
            raise ValueError("Inference requires at least one frame, got 0")
        return natoms, frames

    @staticmethod
    def _frame_types(atype: np.ndarray, nframes: int) -> np.ndarray:
        """Materialize shared species only for the current batch."""
        if atype.ndim == 2:
            return atype
        row = atype.reshape(1, -1)
        return row if nframes == 1 else np.tile(row, (nframes, 1))


class ModelEvaluator(_InputLayout, ABC):
    """Evaluate a loaded model with frame-major inputs and named outputs."""

    model_path: str | None
    metadata: dict[str, Any]
    _model_output_def: ModelOutputDef
    auto_batch_size: AutoBatchSize | None

    def _bind_interface(self, output_def: ModelOutputDef | None) -> None:
        """Bind the selected head's input dimensions and requested output schema."""
        self.output_def = self._model_output_def if output_def is None else output_def
        self._output_kind = self.metadata["output_kind"]
        self._rcut = float(self.metadata["rcut"])
        self._type_map = list(self.metadata["type_map"])
        self._is_spin = bool(self.metadata["is_spin"])

    @cached_property
    def _output_keys(self) -> dict[str, str]:
        """Resolve public names using the selected head's requested quantities."""
        return {
            source: key
            for source, (key, _) in self.output_def.public_keys(
                self._output_kind
            ).items()
        }

    @cached_property
    def _request_defs(self) -> tuple[list[OutputVariableDef], list[OutputVariableDef]]:
        """Separate frame requests from the full set of atomic outputs."""
        outputs = list(self.output_def.var_defs.values())
        frame = [
            x
            for x in outputs
            if x.category
            in (
                OutputVariableCategory.REDU,
                OutputVariableCategory.DERV_R,
                OutputVariableCategory.DERV_C_REDU,
                OutputVariableCategory.DERV_R_DERV_R,
            )
            or (
                x.category == OutputVariableCategory.OUT
                and not x.reducible
                and x.name != "mask"
            )
        ]
        return frame, outputs

    def _get_request_defs(
        self, atomic: bool, *, output: str | None = None
    ) -> list[OutputVariableDef]:
        """Select a single readout or the complete set at a given resolution."""
        if output is not None:
            return [self.output_def[output]]
        return self._request_defs[atomic]

    @staticmethod
    def _needs_atomic_virial(request_defs: list[OutputVariableDef]) -> bool:
        """Only the site derivative requires the atomic virial Jacobian."""
        return any(d.category == OutputVariableCategory.DERV_C for d in request_defs)

    def _get_output_shape(
        self, odef: OutputVariableDef, nframes: int, natoms: int, ngrid: int
    ) -> list[int]:
        if odef.is_query_output():
            return [nframes, ngrid, *odef.shape]
        if odef.category == OutputVariableCategory.DERV_C_REDU:
            return [nframes, *odef.shape[:-1], 9]
        elif odef.category == OutputVariableCategory.REDU:
            return [nframes, *odef.shape, 1]
        elif odef.category == OutputVariableCategory.DERV_C:
            return [nframes, *odef.shape[:-1], natoms, 9]
        elif odef.category in (
            OutputVariableCategory.DERV_R,
            OutputVariableCategory.DERV_R_MAG,
        ):
            return [nframes, *odef.shape[:-1], natoms, 3]
        elif odef.category == OutputVariableCategory.OUT:
            return [nframes, natoms, *odef.shape, 1]
        elif odef.category == OutputVariableCategory.DERV_R_DERV_R:
            return [nframes, 3 * natoms, 3 * natoms]
        else:
            raise RuntimeError("unknown category")

    @staticmethod
    def _output_array(value: Any) -> np.ndarray:
        """Materialize one requested prediction as a host array."""
        return np.asarray(value)

    def _collect_outputs(
        self,
        result: dict,
        request_defs: list[OutputVariableDef],
        keys: tuple[str | None, ...],
        nframes: int,
        natoms: int,
        *,
        ngrid: int = 0,
    ) -> tuple[np.ndarray, ...]:
        """Return requested model outputs with the public frame and atom axes."""
        outputs = []
        for d, key in zip(request_defs, keys, strict=True):
            shape = self._get_output_shape(d, nframes, natoms, ngrid)
            value = result.get(key)
            if value is not None:
                value = self._output_array(value)
                # Tensor derivatives have shape (frame, atom, *components,
                # Cartesian). DeepTensor exposes components before atoms.
                if (
                    value.ndim > 3
                    and value.shape[-2] != 1
                    and d.category
                    in (
                        OutputVariableCategory.DERV_R,
                        OutputVariableCategory.DERV_C,
                    )
                ):
                    value = np.moveaxis(value, 1, -2)
            outputs.append(
                np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                if value is None
                else value.reshape(shape)
            )
        return tuple(outputs)

    def _batch_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        *,
        copy_shared: bool = True,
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
        natoms, nframes = self._get_natoms_and_nframes(positions, types)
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
        fparam, aparam = _standardize_fparam_aparam(
            fparam,
            aparam,
            nframes,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
            copy_shared=copy_shared,
        )
        return positions, cells, types, fparam, aparam, nframes, natoms

    def _eval_func(self, inner_func: Callable, numb_test: int, natoms: int) -> Callable:
        """Adapt one batch to an automatically sized frame sequence."""
        if self.auto_batch_size is None:
            return inner_func
        return partial(self.auto_batch_size.execute_all, inner_func, numb_test, natoms)

    @staticmethod
    def _named_outputs(
        request_defs: list[OutputVariableDef], outputs: tuple | np.ndarray
    ) -> dict[str, np.ndarray]:
        """Preserve the frame axis when the batcher unwraps one output."""
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        return {d.name: v for d, v in zip(request_defs, outputs, strict=True)}

    def close(self) -> None:
        """Release resources owned by the evaluator."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @abstractmethod
    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        atomic: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Evaluate the requested quantities and restore their frame and site axes."""

    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""
        return self._rcut

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        if self._type_map:
            return len(self._type_map)
        return int(self.metadata.get("ntypes", 0))

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return self._type_map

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

    @cached_property
    def model_type(self) -> type["DeepEval"]:
        """Select the public evaluator once from the model's output category."""
        from deepmd.infer.model_type import (
            evaluator_type,
        )

        return evaluator_type(self._output_kind)

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return list(self.metadata["sel_type"])

    def get_numb_dos(self) -> int:
        """Return the number of DOS bins."""
        if self.metadata["output_kind"] != "dos":
            return 0
        return int(self._model_output_def["dos"].shape[0])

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

    def get_has_spin(self) -> bool:
        """Check if the model has spin atom types."""
        return self._is_spin

    def get_use_spin(self) -> list[bool]:
        """Return one spin flag per element for a magnetic model."""
        return list(self.metadata.get("use_spin", ()))

    def get_has_hessian(self) -> bool:
        """Whether the model returns the energy Hessian by default."""
        return False

    def get_supports_hessian(self) -> bool:
        """Whether a request for the energy Hessian can be satisfied."""
        return self.get_has_hessian()

    def get_ntypes_spin(self) -> int:
        """Spin vectors belong to atoms and require no separate input types."""
        return 0

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        raise NotImplementedError

    def get_model_size(self) -> dict:
        """Get model parameter count."""
        raise NotImplementedError(
            "NumPy reference models do not provide parameter counts. "
            "Use a .pt checkpoint or a .pt2 or .pte archive with model weights."
        )

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics."""
        raise NotImplementedError

    @abstractmethod
    def get_model(self) -> Any:
        """Return the model object used for evaluation."""

    def graph_freezer(
        self, freeze_requested: bool
    ) -> Callable[[str], list[str]] | None:
        """Return a single-domain exporter for the selected head, if supported.

        When only probing eligibility, the caller does not invoke the exporter.
        A requested export must retain its weights after the evaluator closes.
        """
        return None

    @abstractmethod
    def serialize(self) -> dict[str, Any]:
        """Return the selected model tree and its trained weights."""


def _cast_output_dtype(array: np.ndarray, dtype: str) -> np.ndarray:
    """Convert a native-precision prediction to the requested output dtype."""
    if dtype == "native":
        return array
    if dtype == "fp32":
        return array.astype(np.float32)
    if dtype == "fp64":
        return array.astype(np.float64)
    raise ValueError(f"Unknown dtype {dtype!r}; expected 'fp32', 'fp64', or 'native'.")


def _is_numpy_model(source: "_ModelSource") -> bool:
    """Identify NumPy models without importing Torch for reference evaluation."""
    if isinstance(source, str):
        return is_portable_model(source)
    if isinstance(source, dict):
        return False

    # Torch modules can inherit from the NumPy model class. A live module
    # necessarily has Torch loaded, even when the caller imports it indirectly.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(source, torch.nn.Module):
        return False

    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.spin_model import (
        SpinModel,
    )

    if isinstance(source, (BaseModel, SpinModel)):
        return True
    raise TypeError(
        "Expected a model path, live model or serialized model record, "
        f"got {type(source).__name__}."
    )


class DeepEval(_InputLayout, ABC):
    """Load a model and select the evaluator for its predicted quantity.

    Parameters
    ----------
    model_file : str, path-like, model or dict
        A portable file (``.dp``, ``.yaml`` or ``.yml``) or a live NumPy model runs
        the reference calculation. A checkpoint (``.pt``), frozen program
        (``.pt2`` or ``.pte``), live module or serialized model record uses
        PyTorch. A registered model name resolves to its local file.
    *args : list
        Positional arguments.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        The ASE neighbor list class to produce the neighbor list. If None, the
        neighbor list will be built natively in the model.
    **kwargs : dict
        Keyword arguments.
    """

    def __new__(
        cls,
        model_file: "_ModelSource",
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        **kwargs: Any,
    ) -> Self:
        source = (
            resolve_model_source(fspath(model_file))
            if isinstance(model_file, (str, PathLike))
            else model_file
        )
        if _is_numpy_model(source):
            from deepmd.infer.reference import ReferenceSession as Evaluator
        else:
            from deepmd.infer.session import InferenceSession as Evaluator

        evaluator = Evaluator(
            source,
            None,
            *args,
            auto_batch_size=auto_batch_size,
            neighbor_list=neighbor_list,
            **kwargs,
        )
        # Only the loaded head determines the quantity, property dimensions
        # and derivatives requested by its public interface.
        model_type = evaluator.model_type
        if cls is not DeepEval and not issubclass(cls, model_type):
            evaluator.close()
            raise ValueError(
                f"{cls.__name__} cannot evaluate the selected model. "
                f"Use {model_type.__name__} for this output type."
            )
        wrapper = super().__new__(model_type if cls is DeepEval else cls)
        wrapper.model_file = evaluator.model_path
        wrapper.deep_eval = evaluator
        evaluator.output_def = wrapper.output_def
        return wrapper

    def close(self) -> None:
        """Release resources held by the model evaluator."""
        self.deep_eval.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @property
    @abstractmethod
    def output_def(self) -> ModelOutputDef:
        """Returns the output variable definitions."""

    def serialize(self) -> dict[str, Any]:
        """Return the selected model tree and its trained weights."""
        return self.deep_eval.serialize()

    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""
        return self.deep_eval.get_rcut()

    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""
        return self.deep_eval.get_ntypes()

    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""
        return self.deep_eval.get_type_map()

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this DP."""
        return self.deep_eval.get_dim_fparam()

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return self.deep_eval.has_default_fparam()

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return self.deep_eval.has_chg_spin_ebd()

    def has_default_chg_spin(self) -> bool:
        """Check if the model has default charge_spin values."""
        return self.deep_eval.has_default_chg_spin()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this DP."""
        return self.deep_eval.get_dim_aparam()

    @property
    def _features(self) -> "InferenceSession":
        """Require an evaluator with access to the internal model features."""
        from deepmd.infer.reference import (
            ReferenceSession,
        )

        if isinstance(self.deep_eval, ReferenceSession):
            raise NotImplementedError(
                "NumPy reference models do not provide feature extraction. "
                "Use a .pt checkpoint or a .pt2 or .pte archive with model weights."
            )
        return self.deep_eval

    def eval_descriptor(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        dtype: str = "native",
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate descriptors by using this DP.

        Parameters
        ----------
        coords
            The coordinates of atoms.
            The array should be of size nframes x natoms x 3
        cells
            The cell of the region.
            If None then non-PBC is assumed, otherwise using PBC.
            The array should be of size nframes x 9
        atom_types
            The atom types
            The list should contain natoms ints
        fparam
            The frame parameter.
            The array can be of size :
            - nframes x dim_fparam.
            - dim_fparam. Then all frames are assumed to be provided with the same fparam.
        aparam
            The atomic parameter
            The array can be of size :
            - nframes x natoms x dim_aparam.
            - natoms x dim_aparam. Then all frames are assumed to be provided with the same aparam.
            - dim_aparam. Then all frames and atoms are provided with the same aparam.
        mixed_type
            Whether to perform the mixed_type mode.
            If True, the input data has the mixed_type format (see doc/model/train_se_atten.md),
            in which frames in a system may have different natoms_vec(s), with the same nloc.
        dtype
            Output dtype: ``"fp32"``, ``"fp64"``, or ``"native"``.

        Returns
        -------
        descriptor
            Descriptors.
        """
        descriptor = self._features.eval_descriptor(
            coords, cells, atom_types, fparam=fparam, aparam=aparam, **kwargs
        )
        return _cast_output_dtype(descriptor, dtype)

    def eval_fitting_last_layer(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        dtype: str = "native",
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate fitting before last layer by using this DP.

        Parameters
        ----------
        coords
            The coordinates of atoms.
            The array should be of size nframes x natoms x 3
        cells
            The cell of the region.
            If None then non-PBC is assumed, otherwise using PBC.
            The array should be of size nframes x 9
        atom_types
            The atom types
            The list should contain natoms ints
        fparam
            The frame parameter.
            The array can be of size :
            - nframes x dim_fparam.
            - dim_fparam. Then all frames are assumed to be provided with the same fparam.
        aparam
            The atomic parameter
            The array can be of size :
            - nframes x natoms x dim_aparam.
            - natoms x dim_aparam. Then all frames are assumed to be provided with the same aparam.
            - dim_aparam. Then all frames and atoms are provided with the same aparam.
        mixed_type
            Whether to perform the mixed_type mode.
            If True, the input data has the mixed_type format (see doc/model/train_se_atten.md),
            in which frames in a system may have different natoms_vec(s), with the same nloc.
        dtype
            Output dtype: ``"fp32"``, ``"fp64"``, or ``"native"``.

        Returns
        -------
        fitting
            Fitting output before last layer.
        """
        fitting = self._features.eval_fitting_last_layer(
            coords, cells, atom_types, fparam=fparam, aparam=aparam, **kwargs
        )
        return _cast_output_dtype(fitting, dtype)

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        dtype: str = "fp32",
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the descriptor, atomic feature, and structural feature.

        A single forward pass produces all three embeddings without force or
        virial autograd. The descriptor is the per-atom local-environment
        representation; the atomic feature is the activation after the last
        fitting hidden layer; the structural feature is the masked atom-sum of
        the atomic feature, a whole-structure summary. For models with a single
        shared fitting network, projecting the structural feature through the
        fitting output layer reproduces the (bias-free) total energy. The output
        precision is selected by ``dtype`` and defaults to float32.

        Parameters
        ----------
        coords
            The coordinates of atoms.
            The array should be of size nframes x natoms x 3
        cells
            The cell of the region.
            If None then non-PBC is assumed, otherwise using PBC.
            The array should be of size nframes x 9
        atom_types
            The atom types
            The list should contain natoms ints
        fparam
            The frame parameter.
            The array can be of size :
            - nframes x dim_fparam.
            - dim_fparam. Then all frames are assumed to be provided with the same fparam.
        aparam
            The atomic parameter
            The array can be of size :
            - nframes x natoms x dim_aparam.
            - natoms x dim_aparam. Then all frames are assumed to be provided with the same aparam.
            - dim_aparam. Then all frames and atoms are provided with the same aparam.
        mixed_type
            Whether to perform the mixed_type mode.
            If True, the input data has the mixed_type format (see doc/model/train_se_atten.md),
            in which frames in a system may have different natoms_vec(s), with the same nloc.
        dtype
            Output dtype: ``"fp32"``, ``"fp64"``, or ``"native"``.
        **kwargs
            Additional model inputs, such as ``charge_spin``, the
            frame-level charge and spin multiplicity of a charge-conditioned
            model, of size nframes x 2.

        Returns
        -------
        descriptor
            The per-atom descriptor, of size nframes x natoms x dim_descriptor.
        atomic_feature
            The per-atom last hidden activation, of size
            nframes x natoms x dim_hidden.
        structural_feature
            The per-structure pooled feature, of size nframes x dim_hidden.

        Raises
        ------
        NotImplementedError
            If the loaded model does not support embedding extraction.
        """
        return self._features.eval_embedding(
            coords,
            cells,
            atom_types,
            fparam=fparam,
            aparam=aparam,
            dtype=dtype,
            **kwargs,
        )

    def eval_typeebd(self) -> np.ndarray:
        """Evaluate output of type embedding network by using this model.

        Returns
        -------
        np.ndarray
            The output of type embedding network. The shape is [ntypes, o_size],
            where ntypes is the number of types, and o_size is the number of nodes
            in the output layer.

        Raises
        ------
        KeyError
            If the model does not enable type embedding.

        Examples
        --------
        >>> from deepmd.infer import DeepPotential
        >>> dp = DeepPotential("model.pt")
        >>> dp.eval_typeebd()
        """
        return self._features.eval_typeebd()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.deep_eval.get_sel_type()

    def _get_sel_natoms(self, atype: np.ndarray) -> int:
        return np.sum(np.isin(atype, self.get_sel_type()).astype(int))

    @property
    def has_spin(self) -> bool:
        """Check if the model has spin."""
        return self.deep_eval.get_has_spin()

    @property
    def use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model.

        Returns
        -------
        list[bool]
            A list of bool indicating whether each atom type uses spin.
            Empty list if the model does not have spin.
        """
        return self.deep_eval.get_use_spin()

    @property
    def has_hessian(self) -> bool:
        """Whether the model returns the energy Hessian by default."""
        return self.deep_eval.get_has_hessian()

    @property
    def supports_hessian(self) -> bool:
        """Whether the model can return the energy Hessian on request."""
        return self.deep_eval.get_supports_hessian()

    def get_ntypes_spin(self) -> int:
        """Return the number of separate spin types in the input type map."""
        return self.deep_eval.get_ntypes_spin()

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        return self.deep_eval.get_model_def_script()

    def get_model_size(self) -> dict:
        """Get model parameter count."""
        return self.deep_eval.get_model_size()

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics."""
        return self.deep_eval.get_observed_types()

    def get_model(self) -> Any:
        """Return the model object used for evaluation."""
        return self.deep_eval.get_model()
