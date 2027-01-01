# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from abc import (
    ABC,
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import torch

from deepmd.components import (
    PluginRegistry,
    PluginVariant,
    model_components,
)
from deepmd.dpmodel.definition import (
    record_definition,
)
from deepmd.execution.heads import (
    BaseFitting,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )


def model_uses_bounded_neighbors(model: Any) -> bool:
    """Return whether the model uses a selection limit inside its cutoff.

    A term requiring the full cutoff always takes precedence. Otherwise
    the head and every component must select full neighborhoods. Embedding
    tables and device kernels consume this selection without changing it.
    """
    atomic = model.atomic_model
    if atomic.requires_full_neighbors():
        return False
    return not (
        getattr(model, "full_graph_head", False) and model.can_use_full_neighbors()
    )


def get_property_var_name(model: Any) -> str | None:
    """Read optional property metadata from a live model or a frozen program."""
    getter = getattr(model, "get_var_name", None)
    if getter is None:
        return None
    try:
        return getter()
    except NotImplementedError:
        return None


def model_output_kind(model: Any) -> str:
    """Identify the physical quantity declared by a model.

    Plugins and serialized programs can describe their outputs through
    ``model_output_type()`` alone. A property can have the same name as a
    physical output, so its metadata takes precedence over fixed names.
    """
    kind = getattr(model, "output_kind", None)
    if kind is not None:
        return kind
    if get_property_var_name(model) is not None:
        return "property"
    names = model.model_output_type()
    for name, kind in (
        ("energy", "ener"),
        ("dos", "dos"),
        ("density", "density"),
        ("population", "population"),
        ("dipole", "dipole"),
        ("polar", "polar"),
        ("polarizability", "polar"),
    ):
        if name in names:
            return kind
    raise RuntimeError(f"Unknown model outputs {names!r}")


class BaseModel(ABC, PluginVariant, PluginRegistry, registry="model"):
    """Public model operations and the component registry for physical outputs."""

    # Charge and multiplicity used to fold a state-dependent expert router.
    fixed_charge_spin: tuple[float, float] | None = None

    @property
    def definition(self) -> dict[str, Any]:
        """Return the construction options in the current element order."""
        return record_definition(self, self._definition)

    @definition.setter
    def definition(self, value: dict[str, Any]) -> None:
        self._definition = value
        if (names := (value.get("info") or {}).get("observed_type")) is not None:
            self.atomic_model.observed_type = names

    @staticmethod
    def _validate_plugin(cls: type) -> None:
        """Require a model to implement the graph lower."""
        graph = getattr(cls, "forward_common_lower_graph", None)
        if (
            not callable(graph)
            or getattr(graph, "__isabstractmethod__", False)
            or any(
                callable(getattr(cls, method, None))
                for method in (
                    "call_lower",
                    "call_common_lower",
                    "forward_lower",
                    "forward_common_lower",
                )
            )
        ):
            raise TypeError(
                f"Model {cls.__name__} must implement forward_common_lower_graph "
                "without a fixed-width neighbor-list lower."
            )

    @classmethod
    def for_fitting(cls, fitting: BaseFitting) -> type:
        """Choose a model from the fitted quantity, independent of the fitting name."""
        return cls._lookup(fitting.output_kind) or cls.get_class_by_type("standard")

    @abstractmethod
    def __call__(self, *args: Any, **kwds: Any) -> Any:
        """Evaluate the model on the inputs defined by its physical head."""

    @abstractmethod
    def get_type_map(self) -> list[str]:
        """Get the type map."""

    @abstractmethod
    def get_rcut(self) -> float:
        """Get the cut-off radius."""

    @abstractmethod
    def get_dim_fparam(self) -> int:
        """Return the number of scalar parameters per frame."""

    @abstractmethod
    def get_dim_aparam(self) -> int:
        """Return the number of scalar parameters per atom."""

    @abstractmethod
    def get_sel_type(self) -> list[int]:
        """Return contributing atom types, or an empty list for all types."""

    @abstractmethod
    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """

    @abstractmethod
    def model_output_type(self) -> list[str]:
        """Get the output type for the model."""

    def has_grid(self) -> bool:
        """Return whether the model evaluates queries at input grid points."""
        return False

    def has_spin(self) -> bool:
        """Return whether the model takes per-atom spin and predicts its response."""
        return False

    def has_chg_spin_ebd(self) -> bool:
        """Return whether the model conditions on charge and spin embedding."""
        return False

    def get_dim_chg_spin(self) -> int:
        """Return the runtime width of the charge and spin condition.

        The width is zero if the condition is absent or folded into tables.
        """
        return 0

    def get_default_chg_spin(self) -> list | None:
        """Return the default charge and spin multiplicity, or None if unset.

        Use ``has_chg_spin_ebd()`` to check whether the model uses this condition.
        """
        return None

    def get_var_name(self) -> str | None:
        """Return the fitted variable name for a property model, otherwise None."""
        return None

    def get_task_dim(self) -> int:
        """Return the property output dimension (property models only).

        Raises
        ------
        NotImplementedError
            If the model is not a property model.
        """
        raise NotImplementedError("get_task_dim: property models only")

    def get_intensive(self) -> bool:
        """Return whether the fitted property is intensive."""
        return False

    @abstractmethod
    def serialize(self) -> dict:
        """Serialize the model.

        Returns
        -------
        dict
            The serialized data
        """

    @classmethod
    @torch.inference_mode(False)
    def deserialize(cls, data: dict) -> Self:
        """Restore a portable model with the fitting and geometry it records."""
        if cls is not cls._registry_owner:
            raise NotImplementedError(f"Not implemented in class {cls.__name__}")
        kind = data.get("type", "standard")
        if kind != "standard":
            return cls.get_class_by_type(kind).deserialize(data)
        # A learned head declares its geometry. Select and restore it once,
        # then let the matching atomic model bind that same instance.
        fitting = BaseFitting.deserialize(data["fitting"])
        return cls.for_fitting(fitting).deserialize({**data, "fitting": fitting})

    model_def_script: str
    """The model definition script."""
    min_nbor_dist: float | None
    """The minimum distance between two atoms. Used for model compression.
    None when skipping neighbor statistics.
    """

    @abstractmethod
    def get_model_def_script(self) -> str:
        """Get the model definition script."""

    @abstractmethod
    def get_min_nbor_dist(self) -> float | None:
        """Get the minimum distance between two atoms."""

    def get_nnei(self) -> int:
        """Return the selected capacity, independent of the current frame."""
        return self.get_nsel()

    @abstractmethod
    def get_nsel(self) -> int:
        """Return the total number of neighbor slots per physical atom."""

    @classmethod
    def resolve_selection(cls, config: dict, selector: "UpdateSel") -> dict:
        """Dispatch training input to the model that owns its neighborhood."""
        kind, descriptor = model_components(config)
        if descriptor is not config.get("descriptor"):
            config = {**config, "descriptor": descriptor}
        return cls.get_class_by_type(kind).update_sel(config, selector)

    @classmethod
    @abstractmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Resolve the component's neighbor settings before construction."""

    @abstractmethod
    def get_observed_type_list(self) -> list[str]:
        """Estimate observed elements when observation metadata is unavailable.

        A type is inferred to be present if any component of its first output
        bias exceeds 1e-6 in magnitude.
        """

    def enable_compression(
        self,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Enable model compression by tabulation.

        Parameters
        ----------
        table_extrapolate
            Factor extending the tabulation domain for extrapolation.
        table_stride_1
            Grid spacing in the primary domain.
        table_stride_2
            Grid spacing in the extrapolation domain.
        check_frequency
            Frequency stored in the SE table metadata. SE extrapolates along
            the endpoint tangent without periodic range checks. DPA4C uses
            a finite radial domain.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support compression."
        )

    @classmethod
    def from_config(cls, model_params: dict) -> Self:
        """Construct a registered model whose input fields are constructor arguments."""
        options = model_params.copy()
        options.pop("type", None)
        model = cls(**options)
        model.model_def_script = json.dumps(model_params)
        return model
