# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select the prediction interface of a model head and expose its features."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Self,
)

from deepmd.infer.session import (
    open_session,
)
from deepmd.infer.session.base import (
    ModelInfo,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    import ase.neighborlist
    import numpy as np
    import torch

    from deepmd.batch_size import (
        AutoBatchSize,
    )
    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.infer.session import (
        ModelInput,
    )
    from deepmd.infer.session.base import (
        ModelEvaluator,
    )


DEFAULT_GRID_BATCH_SIZE = 4096


class DeepEval(ModelInfo):
    """Load a model and select the evaluator for its predicted quantity.

    Parameters
    ----------
    model_file : str, path-like, model or dict
        A portable file (``.dp``, ``.yaml`` or ``.yml``) or a live NumPy model runs
        the reference calculation. A checkpoint (``.pt``), frozen program
        (``.pt2`` or ``.pte``), live module or serialized model record uses
        PyTorch. A string can name a registered model. A path object
        identifies a local file or prefix.
    head : str or 0, optional
        Select a checkpoint task by name or alias. Omit ``head`` to select
        ``Default`` by name or alias. Pass 0 to evaluate the first recorded task.
    device : str or torch.device, optional
        Device for PyTorch execution. Compiled packages retain their target.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        True enables automatic frame batching. False disables it. A positive
        integer sets the initial budget in atoms per batch. Each grid point
        counts as one atom. A positive ``DP_INFER_BATCH_SIZE`` overrides the
        initial budget. Pass a compatible AutoBatchSize to reuse its budget.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        Pass a dedicated ASE neighbor-list instance for a bounded local term.
        Evaluation updates its cached neighbors and may adjust its cutoffs and
        pair options. Complete molecules without local terms, live NumPy models
        and grid models do not accept external lists.
    nlist_backend : str, default: "auto"
        For bounded PyTorch searches, choose ``"auto"``, ``"native"``, ``"vesin"``
        or ``"nv"``. The default selects a search for the device. Grid and
        spin models require ``"auto"`` or ``"native"``, as does an ASE instance.
    neighbor_graph_method : str, default: "auto"
        For full PyTorch neighborhoods, leave ``nlist_backend="auto"`` and
        omit ``neighbor_list``. The default depends on the device, frame
        count and number of atoms per frame. Explicit choices are ``"dense"``,
        ``"ase"``, ``"cell"``, ``"vesin"`` and ``"nv"``. The CPU-only ``"cell"``
        search transfers the graph to the model device.
    neighbor_skin : float, default: 0.0
        Search skin in Å for PyTorch models. Zero disables Verlet caching.
    """

    _evaluators: ClassVar[dict[str, type[DeepEval]]]
    model_path: str | None
    session: ModelEvaluator

    def __new__(
        cls,
        model_file: ModelInput,
        *,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
        head: CheckpointHead = None,
        device: str | torch.device | None = None,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
    ) -> Self:
        session = open_session(
            model_file,
            auto_batch_size=auto_batch_size,
            neighbor_list=neighbor_list,
            head=head,
            device=device,
            nlist_backend=nlist_backend,
            neighbor_graph_method=neighbor_graph_method,
            neighbor_skin=neighbor_skin,
        )
        return cls._from_session(session)

    @classmethod
    def _from_session(cls, session: ModelEvaluator) -> Self:
        kind = session.output_kind
        model_type = cls._evaluators.get(kind)
        if model_type is None:
            session.close()
            raise RuntimeError(f"Unknown model output kind {kind!r}")
        if cls is not DeepEval and not issubclass(cls, model_type):
            session.close()
            raise ValueError(
                f"{cls.__name__} cannot evaluate the selected model. "
                f"Use {model_type.__name__} for this output type."
            )
        evaluator = super().__new__(model_type if cls is DeepEval else cls)
        evaluator.session = session
        evaluator.model_path = session.model_path
        evaluator.output_def = session.output_def
        return evaluator

    @property
    def _metadata(self) -> dict[str, Any]:
        return self.session.current_metadata()

    @property
    def metadata(self) -> dict[str, Any]:
        """Return an independent snapshot of the selected model's metadata."""
        return deepcopy(self.session.current_metadata())

    @property
    def head(self) -> str | None:
        """Canonical task name of the selected branch, when recorded."""
        return self.session.head

    @property
    def available_outputs(self) -> frozenset[str]:
        """Public output names that this loaded model can compute."""
        return self.session.available_outputs

    def require_outputs(self, outputs: str | Iterable[str]) -> None:
        """Ensure every named output is computed by this loaded model.

        Parameters
        ----------
        outputs : str or Iterable[str]
            One public output name or an iterable of public output names.

        Raises
        ------
        ValueError
            If a requested name is not part of the model's public schema.
        NotImplementedError
            If a requested output is unavailable in this session.
        """
        self.session.require_outputs(outputs)

    def close(self) -> None:
        """Release resources held by the model evaluator."""
        self.session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    @cached_property
    def _readout(self) -> tuple[str, str]:
        """Bind site and frame names for a reduced fitting head."""
        readout = self.output_def.readout(self.output_kind)
        if readout is None:
            raise ValueError("This head has no frame reduction.")
        return readout.atomic, readout.frame

    def predict(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        *,
        atomic: bool = False,
        output: str | tuple[str, ...] | None = None,
        request_virial: bool = True,
        hessian: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        spin: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        grid: np.ndarray | None = None,
        grid_batch_size: int | None = DEFAULT_GRID_BATCH_SIZE,
        mixed_type: bool = False,
    ) -> dict[str, np.ndarray]:
        """Evaluate named quantities on one or more frames.

        Parameters
        ----------
        coords : np.ndarray
            Cartesian positions in angstrom with shape (nframes, natoms, 3).
        cells : np.ndarray or None
            Periodic cell vectors in angstrom with shape (nframes, 9).
            Use None for a nonperiodic system.
        atom_types : list[int] or np.ndarray
            Integer indices in model order with shape (natoms,) for shared
            types or (nframes, natoms) for frame-dependent types. The shape
            determines the frame axis independently of ``mixed_type``.
        atomic : bool, optional
            Include site contributions and the validity mask.
        output : str or tuple of str, optional
            Select public fields by name, overriding ``atomic`` and
            ``request_virial``. Leave ``hessian=False`` when selecting fields
            by name and include ``"hessian"`` for this derivative. For example,
            ``output="energy"`` skips force and virial differentiation on a
            live energy model. A frozen program retains its exported computation.
        request_virial : bool, optional
            With ``output`` omitted and ``atomic=False``, set this to False
            to omit the frame virial. Atomic energy output includes both
            frame and atomic virials.
        hessian : bool, optional
            Add the exact coordinate Hessian to an energy prediction.
            Use ``output="hessian"`` to return only the matrix.
        fparam, aparam : np.ndarray, optional
            Frame parameters have shape (nframes, dim_fparam). Atomic
            parameters have shape (nframes, natoms, dim_aparam). Omit the
            frame axis for shared values. One atomic parameter vector may
            also be shared by every atom.
        spin : np.ndarray, optional
            Magnetic models require spin vectors in μB with shape (nframes, natoms, 3).
        charge_spin : np.ndarray, optional
            For explicit conditioning, pass one (charge, multiplicity) pair
            per frame with shape (nframes, 2). NumPy models also accept
            one shared pair. A package with a table rebuild program accepts
            a single state shared by all frames. Omit ``charge_spin`` for
            fixed tables.
        grid : np.ndarray, optional
            Density queries in Å with shape (nframes, ngrid, 3), or (ngrid, 3)
            for one frame. Grid models do not accept atomic parameters.
        grid_batch_size : int or None, default: 4096
            Maximum points per frame in one density block. Use None to
            evaluate the full grid at once.

        Returns
        -------
        dict[str, np.ndarray]
            Frame-major predictions with the same axes as the corresponding
            evaluator's tuple interface. For an energy model these include
            ``energy`` in eV, ``force`` in eV/angstrom and ``virial`` in eV.
            A spin model also returns ``force_mag`` and ``mask_mag``.
            The NumPy reference returns NaNs for implicit derivative fields.
            Explicit requests for unavailable derivatives raise
            ``NotImplementedError``.
        """
        return self.session.eval(
            coords,
            cells,
            atom_types,
            atomic=atomic,
            output=output,
            request_virial=request_virial,
            hessian=hessian,
            fparam=fparam,
            aparam=aparam,
            spin=spin,
            charge_spin=charge_spin,
            grid=grid,
            grid_batch_size=grid_batch_size,
        )

    def serialize(self) -> dict[str, Any]:
        """Return the selected model tree and its trained weights."""
        return self.session.serialize()

    def eval_descriptor(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        dtype: str = "native",
        *,
        charge_spin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the local descriptor for each atom.

        Geometry, type rows, frame and atomic parameters and ``charge_spin``
        follow :meth:`predict`. The result has shape (nframes, natoms, width).
        Set ``dtype`` to ``"native"`` (default), ``"fp32"`` or ``"fp64"``.
        See :meth:`eval_embedding` for supported model sources.
        """
        return self.session.eval_embedding(
            coords,
            cells,
            atom_types,
            fparam=fparam,
            aparam=aparam,
            output="descriptor",
            dtype=dtype,
            charge_spin=charge_spin,
        )

    def eval_fitting_last_layer(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        dtype: str = "native",
        *,
        charge_spin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the last hidden activation of the fitting network for each atom.

        Geometry, type rows, frame and atomic parameters and ``charge_spin``
        follow :meth:`predict`. The result has shape (nframes, natoms, width).
        Set ``dtype`` to ``"native"`` (default), ``"fp32"`` or ``"fp64"``.
        See :meth:`eval_embedding` for supported model sources.
        """
        return self.session.eval_embedding(
            coords,
            cells,
            atom_types,
            fparam=fparam,
            aparam=aparam,
            output="atomic_feature",
            dtype=dtype,
            charge_spin=charge_spin,
        )

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        dtype: str = "fp32",
        *,
        charge_spin: np.ndarray | None = None,
        output: Literal["all", "descriptor", "atomic_feature"] = "all",
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute representations in one forward pass per batch.

        Use a supported PyTorch checkpoint, a live DeePMD PyTorch model,
        a serialized model record or a deployment archive containing the
        weights. Geometry, type rows, frame and atomic parameters and
        ``charge_spin`` follow :meth:`predict`. Set ``dtype`` to ``"fp32"``
        (default), ``"fp64"`` or ``"native"``. The default ``output="all"``
        returns the three arrays below. Set ``output`` to ``"descriptor"``
        or ``"atomic_feature"`` to return just that array.

        Returns
        -------
        descriptor : np.ndarray
            Local environment with shape (nframes, natoms, dim_descriptor).
        atomic_feature : np.ndarray
            Last fitting hidden layer with shape (nframes, natoms, dim_hidden).
        structural_feature : np.ndarray
            Sum of the last hidden features over contributing atoms, with
            shape (nframes, dim_hidden). For a linear combination of models,
            the features come from the first learned component.

        Raises
        ------
        NotImplementedError
            If the loaded model does not support embedding extraction.
        """
        return self.session.eval_embedding(
            coords,
            cells,
            atom_types,
            fparam=fparam,
            aparam=aparam,
            dtype=dtype,
            charge_spin=charge_spin,
            output=output,
        )

    def eval_typeebd(self) -> np.ndarray:
        """Return the species tables exposed by supported descriptors.

        Tables are concatenated along the feature axis.

        Returns
        -------
        np.ndarray
            Learned features with shape (nrows, embedding_width). Rows
            follow the network's type order, including any virtual spin
            types in the backbone. A padding row, when present, comes last.

        Raises
        ------
        KeyError
            If no descriptor exposes a species table through this interface.

        Examples
        --------
        >>> from deepmd.infer import DeepEval
        >>> with DeepEval("model.pt") as dp:
        ...     features = dp.eval_typeebd()
        """
        return self.session.eval_typeebd()

    @property
    def has_hessian(self) -> bool:
        """Whether the model returns the energy Hessian by default."""
        return self.session.returns_hessian_by_default

    @property
    def supports_hessian(self) -> bool:
        """Whether the model can return the energy Hessian on request."""
        return self.session.supports_hessian

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        return self.session.get_model_def_script()

    def get_model_size(self) -> dict:
        """Count unique parameters in the selected task and its components.

        A shared weight counts once per component that owns it and once
        in the total. The total also includes independent long-range
        networks. Buffers do not contribute.
        """
        return self.session.get_model_size()

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics."""
        return self.session.get_observed_types()

    def get_model(self) -> Any:
        """Return the live model or the program bound to this session.

        Open a new session after changing the element order of a live model
        or the pair exclusions used by a PyTorch neighbor search.
        """
        return self.session.get_model()
