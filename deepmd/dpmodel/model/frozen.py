# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )

from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableDef,
)

from .base_model import (
    BaseModel,
    graph_model,
)


@BaseModel.register("frozen")
class FrozenModel(NativeOP, BaseModel):
    """Load model from a frozen model file, which cannot be trained.

    Predictions and output definitions come from the restored model.
    Serialization stores the inner model's data independently of its path.

    Parameters
    ----------
    model_file : str
        The path to the frozen model file.
    """

    def __init__(self, model_file: str, **kwargs: Any) -> None:
        super().__init__()
        self.model_file = model_file
        self.model = self._load_model(model_file)

    @staticmethod
    def _load_model(model_file: str) -> Any:
        """Restore an Array API model from its portable weights."""
        from deepmd.dpmodel.serialization import (
            deserialize_model,
        )
        from deepmd.export.reader import (
            read_model,
        )

        return deserialize_model(read_model(model_file))

    @property
    def graph_model(self) -> BaseModel:
        """Return the model that owns the input layout and output definitions."""
        return graph_model(self.model)

    def call(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass."""
        return self.model(*args, **kwargs)

    def fitting_output_def(self) -> FittingOutputDef:
        """Return the fitted quantities before masks and derivatives."""
        return self.graph_model.atomic_model.fitting_output_def()

    def model_output_def(self) -> ModelOutputDef:
        """Return the physical outputs, including reductions and derivatives."""
        return self.model.model_output_def()

    def translated_output_def(self) -> dict[str, OutputVariableDef]:
        """The selected head owns the public output names and axes."""
        return self.graph_model.translated_output_def()

    def get_var_name(self) -> str | None:
        return self.graph_model.get_var_name()

    def get_task_dim(self) -> int:
        return self.graph_model.get_task_dim()

    def get_intensive(self) -> bool:
        return self.graph_model.get_intensive()

    def get_numb_dos(self) -> int:
        return self.graph_model.get_numb_dos()

    def get_rcut(self) -> float:
        """Get the cut-off radius."""
        return self.model.get_rcut()

    def get_type_map(self) -> list[str]:
        """Get the type map."""
        return self.model.get_type_map()

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.model.get_sel()

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return self.model.get_dim_fparam()

    def has_default_fparam(self) -> bool:
        return self.graph_model.has_default_fparam()

    def get_default_fparam(self) -> list[float] | None:
        return self.graph_model.get_default_fparam()

    def has_grid(self) -> bool:
        return self.graph_model.has_grid()

    def has_spin(self) -> bool:
        return self.graph_model.has_spin()

    def has_chg_spin_ebd(self) -> bool:
        return self.graph_model.has_chg_spin_ebd()

    def get_dim_chg_spin(self) -> int:
        return self.graph_model.get_dim_chg_spin()

    def get_default_chg_spin(self) -> list | None:
        return self.graph_model.get_default_chg_spin()

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return self.model.get_dim_aparam()

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return self.model.get_sel_type()

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """
        return self.model.is_aparam_nall()

    def mixed_types(self) -> bool:
        """If true, the model
        1. assumes total number of atoms aligned across frames;
        2. uses a neighbor list that does not distinguish different atomic types.

        If false, the model
        1. assumes total number of atoms of each atom type aligned across frames;
        2. uses a neighbor list that distinguishes different atomic types.
        """
        return self.model.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.model.has_message_passing()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Return whether external neighbor rows need distance sorting."""
        return self.model.need_sorted_nlist_for_lower()

    def get_model_def_script(self) -> str:
        """Get the model definition script."""
        return self.model.get_model_def_script()

    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum neighbor distance."""
        return self.model.get_min_nbor_dist()

    def get_nnei(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        return self.model.get_nnei()

    def get_nsel(self) -> int:
        """Returns the total number of selected neighboring atoms in the cut-off radius."""
        return self.model.get_nsel()

    def model_output_type(self) -> list[str]:
        """Get the output type for the model."""
        return self.model.model_output_type()

    def get_observed_type_list(self) -> list[str]:
        """Get observed types (elements) of the model during data statistics."""
        return self.model.get_observed_type_list()

    def get_dp_atomic_model(self) -> "DPAtomicModel | None":
        """Get the underlying DPAtomicModel by delegating to the inner model."""
        return self.model.get_dp_atomic_model()

    def serialize(self) -> dict:
        """Serialize the model.

        Returns the inner model's serialized data.
        """
        return self.model.serialize()

    @classmethod
    def deserialize(cls, data: dict) -> NoReturn:
        raise RuntimeError("Should not touch here.")

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[dict, float | None]:
        """Update the selection and perform neighbor statistics."""
        return local_jdata, None
