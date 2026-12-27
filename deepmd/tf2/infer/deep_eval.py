# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from typing import (
    TYPE_CHECKING,
    Any,
    Optional,
)

import numpy as np
import tensorflow as tf

from deepmd.config.branches import (
    resolve_checkpoint_head,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
)
from deepmd.dpmodel.output_def import (
    ModelOutputDef,
    OutputVariableDef,
)
from deepmd.infer.batch_size import AutoBatchSize as AutoBatchSizeBase
from deepmd.infer.deep_eval import DeepEval as DeepEvalWrapper
from deepmd.infer.deep_eval import (
    DeepEvalBackend,
)
from deepmd.infer.model_type import (
    evaluator_type,
)
from deepmd.tf2.utils.auto_batch_size import (
    AutoBatchSize,
)

if TYPE_CHECKING:
    import ase.neighborlist


def _decode_list_of_bytes(list_of_bytes: list[bytes]) -> list[str]:
    return [item.decode() for item in list_of_bytes]


def _to_numpy_dict(ret: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        key: value.numpy() if isinstance(value, tf.Tensor) else value
        for key, value in ret.items()
    }


class TF2SavedModelWrapper(tf.Module):
    """Small Python wrapper around the exported TensorFlow SavedModel."""

    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = tf.saved_model.load(model)
        self.type_map = _decode_list_of_bytes(
            self.model.get_type_map().numpy().tolist()
        )
        self.rcut = self.model.get_rcut().numpy().item()
        self.dim_fparam = self.model.get_dim_fparam().numpy().item()
        self.dim_aparam = self.model.get_dim_aparam().numpy().item()
        self.sel_type = self.model.get_sel_type().numpy().tolist()
        self._is_aparam_nall = self.model.is_aparam_nall().numpy().item()
        self._model_output_type = _decode_list_of_bytes(
            self.model.model_output_type().numpy().tolist()
        )
        self._mixed_types = self.model.mixed_types().numpy().item()
        self.min_nbor_dist = (
            self.model.get_min_nbor_dist().numpy().item()
            if hasattr(self.model, "get_min_nbor_dist")
            else None
        )
        self.sel = self.model.get_sel().numpy().tolist()
        self.model_def_script = self.model.get_model_def_script().numpy().decode()
        self.numb_dos = (
            int(self.model.get_numb_dos().numpy())
            if hasattr(self.model, "get_numb_dos")
            else 0
        )
        self._has_default_fparam = (
            self.model.has_default_fparam().numpy().item()
            if hasattr(self.model, "has_default_fparam")
            else False
        )
        self.default_fparam = (
            self.model.get_default_fparam().numpy().tolist()
            if hasattr(self.model, "get_default_fparam")
            else None
        )
        # property models only (absent for other model types).
        self._var_name = (
            self.model.get_var_name().numpy().decode()
            if hasattr(self.model, "get_var_name")
            else None
        )
        self._task_dim = (
            self.model.get_task_dim().numpy().item()
            if hasattr(self.model, "get_task_dim")
            else None
        )
        self._intensive = (
            self.model.get_intensive().numpy().item()
            if hasattr(self.model, "get_intensive")
            else False
        )

    def __call__(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        box: np.ndarray | None = None,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        do_atomic_virial: bool = False,
    ) -> dict[str, np.ndarray]:
        call = self.model.call_atomic_virial if do_atomic_virial else self.model.call
        coord = tf.convert_to_tensor(coord, dtype=tf.float64)
        atype = tf.convert_to_tensor(atype, dtype=tf.int32)
        if box is None:
            box = np.empty((coord.shape[0], 0, 0), dtype=np.float64)
        if fparam is None:
            if self.has_default_fparam():
                fparam = np.broadcast_to(
                    self.get_default_fparam(), (coord.shape[0], self.dim_fparam)
                )
            elif self.dim_fparam:
                raise ValueError(
                    f"TF2 model requires fparam of width {self.dim_fparam}."
                )
            else:
                fparam = np.empty((coord.shape[0], 0), dtype=np.float64)
        if aparam is None:
            if self.dim_aparam:
                raise ValueError(
                    f"TF2 model requires aparam of width {self.dim_aparam}."
                )
            aparam = np.empty((coord.shape[0], coord.shape[1], 0), dtype=np.float64)
        ret = call(
            coord,
            atype,
            tf.convert_to_tensor(box, dtype=tf.float64),
            tf.convert_to_tensor(fparam, dtype=tf.float64),
            tf.convert_to_tensor(aparam, dtype=tf.float64),
        )
        return _to_numpy_dict(ret)

    def get_type_map(self) -> list[str]:
        return self.type_map

    def get_rcut(self) -> float:
        return self.rcut

    def get_dim_fparam(self) -> int:
        return self.dim_fparam

    def get_dim_aparam(self) -> int:
        return self.dim_aparam

    def get_sel_type(self) -> list[int]:
        return self.sel_type

    def is_aparam_nall(self) -> bool:
        return self._is_aparam_nall

    def model_output_type(self) -> list[str]:
        return self._model_output_type

    def mixed_types(self) -> bool:
        return self._mixed_types

    def get_min_nbor_dist(self) -> float | None:
        return self.min_nbor_dist

    def get_sel(self) -> list[int]:
        return self.sel

    def get_model_def_script(self) -> str:
        return self.model_def_script

    def has_default_fparam(self) -> bool:
        return self._has_default_fparam

    def get_default_fparam(self) -> list[float] | None:
        return self.default_fparam

    def get_var_name(self) -> str:
        """Get the name of the property (property models only)."""
        if self._var_name is None:
            raise NotImplementedError
        return self._var_name

    def get_task_dim(self) -> int:
        """Get the output dimension of the property (property models only)."""
        if self._task_dim is None:
            raise NotImplementedError
        return self._task_dim

    def get_intensive(self) -> bool:
        """Whether the property is intensive (property models only)."""
        return self._intensive


class DeepEval(DeepEvalBackend):
    """TensorFlow 2 SavedModel backend implementation of DeepEval."""

    _supports_late_output_def = True

    def __init__(
        self,
        model_file: str,
        output_def: ModelOutputDef,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSizeBase = True,
        head: str | int | None = None,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        **kwargs: Any,
    ) -> None:
        if not model_file.endswith(".savedmodeltf"):
            raise ValueError("TF2 backend only supports .savedmodeltf files")
        if neighbor_list is not None:
            # SavedModel lower calls accept extended tensors, but this wrapper
            # does not yet connect the existing adapter and output fold-back
            # helpers to an ASE Python neighbor-list object.
            raise NotImplementedError(
                "TF2 SavedModel inference does not support a custom ASE "
                "neighbor_list; omit neighbor_list to use the SavedModel's "
                "built-in neighbor-list builder"
            )
        resolve_checkpoint_head(None, head)
        self.output_def = output_def
        self.model_path = model_file
        self.dp = TF2SavedModelWrapper(model_file)
        self.rcut = self.dp.get_rcut()
        self.type_map = self.dp.get_type_map()
        if isinstance(auto_batch_size, bool):
            self.auto_batch_size = AutoBatchSize() if auto_batch_size else None
        elif isinstance(auto_batch_size, int):
            self.auto_batch_size = AutoBatchSize(auto_batch_size)
        elif isinstance(auto_batch_size, AutoBatchSizeBase):
            self.auto_batch_size = auto_batch_size
        else:
            raise TypeError("auto_batch_size should be bool, int, or AutoBatchSize")

    def get_rcut(self) -> float:
        return self.rcut

    def get_ntypes(self) -> int:
        return len(self.type_map)

    def get_type_map(self) -> list[str]:
        return self.type_map

    def get_dim_fparam(self) -> int:
        return self.dp.get_dim_fparam()

    def get_dim_aparam(self) -> int:
        return self.dp.get_dim_aparam()

    def has_default_fparam(self) -> bool:
        return self.dp.has_default_fparam()

    @property
    def model_type(self) -> type["DeepEvalWrapper"]:
        """The evaluator of the model type."""
        return evaluator_type(model_output_kind(self.dp))

    def get_sel_type(self) -> list[int]:
        return self.dp.get_sel_type()

    def get_numb_dos(self) -> int:
        return self.dp.numb_dos

    def get_has_efield(self) -> bool:
        return False

    def get_ntypes_spin(self) -> int:
        return 0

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
        for name in ("charge_spin", "spin", "efield"):
            if kwargs.get(name) is not None:
                raise NotImplementedError(f"TF2 SavedModel does not accept {name}.")
        if kwargs.get("hessian"):
            raise NotImplementedError("TF2 SavedModel does not support the Hessian.")
        coords, cells, atom_types, fparam, aparam, numb_test, natoms = (
            self._batch_inputs(
                coords, cells, atom_types, fparam, aparam, copy_shared=False
            )
        )
        request_defs = self._get_request_defs(atomic)
        out = self._eval_func(self._eval_model, numb_test, natoms)(
            coords, cells, atom_types, fparam, aparam, request_defs
        )
        return self._named_outputs(request_defs, out)

    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
    ) -> tuple[np.ndarray, ...]:
        nframes, natoms = coords.shape[:2]
        if atom_types.ndim == 1:
            atom_types = np.broadcast_to(atom_types, (nframes, natoms))
        batch_output = self.dp(
            coords,
            atom_types,
            box=cells,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=self._needs_atomic_virial(request_defs),
        )

        return self._collect_outputs(batch_output, request_defs, None, nframes, natoms)

    def get_model_def_script(self) -> dict:
        return json.loads(self.dp.get_model_def_script())

    def get_model(self) -> TF2SavedModelWrapper:
        return self.dp
