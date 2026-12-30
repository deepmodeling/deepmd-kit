# SPDX-License-Identifier: LGPL-3.0-or-later
from abc import (
    ABC,
    abstractmethod,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
)

from deepmd.common import (
    j_get_type,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
)
from deepmd.utils.plugin import (
    PluginVariant,
    make_plugin_registry,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.nn.expert_route import (
        ExpertScenario,
    )


def make_base_fitting(
    t_tensor: Any,
    fwd_method_name: str = "forward",
) -> type:
    """Make the base class for the fitting.

    Parameters
    ----------
    t_tensor
        The type of the tensor. used in the type hint.
    fwd_method_name
        Name of the forward method. For dpmodels, it should be "call".
        For torch models, it should be "forward".

    """

    class BF(ABC, PluginVariant, make_plugin_registry("fitting")):
        """Base fitting provides the interfaces of fitting net."""

        uses_output_statistics: bool = True
        """Whether the atomic model fits and applies per-output calibration."""

        vacuum_ref: bool = False
        """Whether every atom is referenced to the isolated atom of its type.

        A fitting that sets it takes the vacuum descriptor of every type in
        its forward; the default holds for fittings without the option.
        """

        def needs_vacuum_descriptor(self) -> bool:
            """Whether the forward takes the vacuum descriptor of every type from the descriptor."""
            return False

        def has_experts(self) -> bool:
            """Returns whether the fitting has a mixture of experts (MoE).

            MoE makes the weights of a linear map depend on the
            task of the model and on the element of the atom (see
            :mod:`deepmd.dpmodel.nn.expert_linear`). Declaring ``True``
            obliges the forward to accept a ``condition`` keyword carrying
            the :class:`~deepmd.dpmodel.nn.expert_route.ExpertCondition`
            of the atoms, and obliges the fitting to implement
            :meth:`merge_experts` and :meth:`expert_options`. Concrete default
            ``False``.
            """
            return False

        def has_expert_router(self) -> bool:
            """Returns whether a router mixes experts.

            Such a fitting is merged before it is exported
            (:meth:`merge_experts`). Concrete default ``False``.
            """
            return False

        def merge_experts(self, scenario: "ExpertScenario") -> "BF":
            """Returns the fitting this fitting is in one scenario.

            The merge adds the increments of the task and the experts at
            their coefficients to the shared weights, and keeps the
            increments of the elements the scenario names. The merged fitting
            has no router and no task of its own; without kept elements it
            has no MoE at all. A fitting without MoE is
            its own merge, the concrete default.
            """
            return self

        def expert_options(self) -> dict[str, Any]:
            """Returns the input options that configure the MoE.

            The keys are options of the input of the fitting and the values
            their present state, so that the input of a merged model follows
            from its fitting. Concrete default ``{}``.
            """
            return {}

        def branch_local_parameters(self) -> list[Any]:
            """Returns the parameters that a shared replica keeps per branch.

            Branches of a multi-task model that share this fitting hold their
            own copies of these parameters, so what a branch computes is
            specific to the branch. They are trained only when several
            branches share the remaining parameters. Concrete default ``[]``.
            """
            return []

        def element_banks(self) -> tuple[list[Any], list[int]]:
            """Returns the parameters with one row per element slot, and the slot of every type.

            Row ``z - 1`` of a bank belongs to the element slot ``z``, which
            the atom types listed with that slot select; slot 0 has no row.
            The fitting reads the row of a slot only for the atoms of its
            types, so the gradient of the rows of the types absent from a
            batch is zero, which data-parallel training uses to reduce the
            rows of the present types alone. Concrete default ``([], [])``.
            """
            return [], []

        def adam_route_patterns(self) -> list[str]:
            """Returns the name patterns that take the AdamW path under HybridMuon.

            The patterns are relative to the fitting and name matrices whose
            rows only a small part of the data constrains, so that an
            orthogonalized step, which moves every row at the same rate, would
            grow them beyond what the data measure. Concrete default ``[]``.
            """
            return []

        def adamw_route_patterns(self) -> list[str]:
            """Return fitting-relative explicit AdamW override patterns for HybridMuon."""
            return []

        def __new__(cls: type, *args: Any, **kwargs: Any) -> Any:
            if cls is BF:
                cls = cls.get_class_by_type(j_get_type(kwargs, cls.__name__))
            return object.__new__(cls)

        @abstractmethod
        def output_def(self) -> FittingOutputDef:
            """Returns the output def of the fitting net."""
            pass

        @abstractmethod
        def fwd(
            self,
            descriptor: t_tensor,
            atype: t_tensor,
            gr: t_tensor | None = None,
            g2: t_tensor | None = None,
            h2: t_tensor | None = None,
            fparam: t_tensor | None = None,
            aparam: t_tensor | None = None,
        ) -> dict[str, t_tensor]:
            """Calculate fitting."""
            pass

        def compute_output_stats(self, merged: Any) -> NoReturn:
            """Update the output bias for fitting net."""
            raise NotImplementedError

        def reinit_exclude(self, exclude_types: list[int] = []) -> None:
            """Reinitialize the per-type output exclusion list.

            Concrete default for fittings without exclusion support: an
            empty list is a no-op; a non-empty list raises, because
            silently ignoring a requested exclusion would degrade the
            model without any signal.

            Parameters
            ----------
            exclude_types
                Atom types whose fitting output is excluded.

            Raises
            ------
            NotImplementedError
                If ``exclude_types`` is non-empty and this fitting does
                not support atom-type exclusion.
            """
            if exclude_types:
                raise NotImplementedError(
                    "this fitting does not support atom-type exclusion"
                )

        @abstractmethod
        def get_type_map(self) -> list[str]:
            """Get the name to each type of atoms."""
            pass

        @abstractmethod
        def change_type_map(
            self, type_map: list[str], model_with_new_type_stat: Any | None = None
        ) -> None:
            """Change the type related params to new ones, according to `type_map` and the original one in the model.
            If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
            """
            pass

        @abstractmethod
        def serialize(self) -> dict:
            """Serialize the obj to dict."""
            pass

        @classmethod
        def deserialize(cls, data: dict) -> "BF":
            """Deserialize the fitting.

            Parameters
            ----------
            data : dict
                The serialized data

            Returns
            -------
            BF
                The deserialized fitting
            """
            if cls is BF:
                return BF.get_class_by_type(data["type"]).deserialize(data)
            raise NotImplementedError(f"Not implemented in class {cls.__name__}")

    setattr(BF, fwd_method_name, BF.fwd)
    delattr(BF, "fwd")

    return BF
