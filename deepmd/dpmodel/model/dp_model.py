# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import (
    Callable,
)
from typing import (
    Any,
    ClassVar,
)

from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.common import (
    NativeOP,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
    model_output_kind,
)
from deepmd.dpmodel.model.make_model import (
    Model,
)
from deepmd.dpmodel.model.model_factory import (
    DPA4_TYPES,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.output_def import (
    OutputVariableDef,
    translate_output,
)
from deepmd.dpmodel.sharing import (
    get_atomic_model_attr,
)


class DPModelBase:
    """Public predictions and fitting statistics shared by the backend models."""

    output_kind: ClassVar[str | None] = None
    fitting_type: ClassVar[type[BaseFitting] | None] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # A native-spin energy may own a linear composition with no single
        # fitting. Its learned components are validated when assembled.
        atomic = self.atomic_model
        if (
            self.fitting_type is not None
            and isinstance(atomic, DPAtomicModel)
            and not isinstance(atomic.fitting_net, self.fitting_type)
        ):
            raise TypeError(
                f"{self.output_kind} requires a {self.fitting_type.__name__} "
                f"fitting, got {type(atomic.fitting_net).__name__}"
            )
        if self.output_kind == "ener" and not atomic.fitting_output_def().is_energy(
            scalar=False
        ):
            raise ValueError(
                "An energy model requires differentiable energy predictions."
            )

    def get_numb_dos(self) -> int:
        """Return the spectral width, or zero for a non-DOS model."""
        if model_output_kind(self) == "dos":
            return self.get_fitting_net().dim_out
        return 0

    def get_var_name(self) -> str | None:
        """Return the configured name of a property, independent of its spelling."""
        if self.output_kind == "property":
            return self.get_fitting_net().var_name
        return None

    def get_task_dim(self) -> int:
        """Return the number of components of a property."""
        if model_output_kind(self) != "property":
            return super().get_task_dim()
        return self.get_fitting_net().dim_out

    def get_intensive(self) -> bool:
        """Return whether the property is normalized by the number of atoms."""
        name = self.get_var_name()
        return name is not None and self.model_output_def()[name].intensive

    def translated_output_def(self) -> dict[str, OutputVariableDef]:
        """Return definitions keyed by the public names of this model."""
        return self.model_output_def().translated(model_output_kind(self))

    def _translate_eager_call(
        self,
        model_ret: dict[str, Array],
        atype: Array,
        do_atomic_virial: bool = False,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Expose local predictions, including any model-specific atom masks."""
        return translate_output(
            self.model_output_def(),
            model_ret,
            model_output_kind(self),
            do_atomic_virial=do_atomic_virial,
            request=request,
        )

    def call(
        self,
        coord: Array,
        atype: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        neighbor_list: NeighborList | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Evaluate local atoms using the model's neighborhood contract.

        A backend may accept a custom neighbor builder for models with a
        bounded neighborhood.
        """
        result = self.call_common(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            neighbor_list=neighbor_list,
            request=request,
        )
        return self._translate_eager_call(
            result, atype, do_atomic_virial=do_atomic_virial, request=request
        )

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[dict, float | None]:
        """Update the selection and perform neighbor statistics.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            data used to do neighbor statistics
        type_map : list[str], optional
            The name of each type of atoms
        local_jdata : dict
            The local data refer to the current class

        Returns
        -------
        dict
            The updated local data
        float
            The minimum distance between two atoms
        """
        if "models" in local_jdata:
            children = []
            distances = []
            for child in local_jdata["models"]:
                if "descriptor" in child:
                    child, distance = cls.update_sel(
                        train_data, local_jdata["type_map"], child
                    )
                    if distance is not None:
                        distances.append(distance)
                children.append(child)
            return {**local_jdata, "models": children}, min(distances, default=None)

        descriptor = local_jdata["descriptor"]
        if "type" not in descriptor and local_jdata.get("type") in DPA4_TYPES:
            descriptor = {"type": "dpa4", **descriptor}
        descriptor, minimum = cls._descriptor_base.update_sel(
            train_data, type_map, descriptor
        )
        return {**local_jdata, "descriptor": descriptor}, minimum

    def get_fitting_net(self) -> BaseFitting:
        """Get the fitting network."""
        fitting = get_atomic_model_attr(self, "fitting_net")
        if fitting is None:
            raise ValueError("The model has no learned fitting network.")
        return fitting

    def get_descriptor(self) -> BaseDescriptor:
        """Get the descriptor."""
        descriptor = get_atomic_model_attr(self, "descriptor")
        if descriptor is None:
            raise ValueError("The model has no learned descriptor.")
        return descriptor

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]]
    ) -> None:
        """Recompute the input statistics of the fitting network from a sample.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        """
        self.get_fitting_net().compute_input_stats(sampled_func)
        if self.atomic_model.has_long_range():
            self.atomic_model.long_range.compute_input_stats(sampled_func)


class DPModelCommon(DPModelBase):
    """Expose predictions on extended atoms for neighbor-list backends."""

    def call_lower(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        *,
        comm_dict: dict | None = None,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Evaluate a supplied neighbor list, retaining the extended derivative axes."""
        result = self.call_common_lower(
            extended_coord,
            extended_atype,
            nlist,
            mapping,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            comm_dict=comm_dict,
            request=request,
        )
        return translate_output(
            self.model_output_def(),
            result,
            model_output_kind(self),
            local=False,
            do_atomic_virial=do_atomic_virial,
            request=request,
        )


class DPModel(DPModelCommon, Model, NativeOP, BaseModel):
    """Bind the shared model interface to the Array API implementation."""

    atomic_model_cls = DPAtomicModel
