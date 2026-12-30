# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select the prediction interface of a model head and expose its features."""

from __future__ import (
    annotations,
)

from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

from deepmd.dpmodel.output_def import (
    readout_names,
)
from deepmd.infer.session import (
    open_session,
)
from deepmd.infer.session.base import (
    ModelInfo,
)

if TYPE_CHECKING:
    import ase.neighborlist
    import numpy as np
    from typing_extensions import (
        Self,
    )

    from deepmd.execution.runtime.budget import (
        AutoBatchSize,
    )
    from deepmd.infer.session import (
        ModelInput,
    )
    from deepmd.infer.session.base import (
        ModelEvaluator,
    )


class DeepEval(ModelInfo):
    """Load a model and select the evaluator for its predicted quantity.

    Parameters
    ----------
    model_file : str, path-like, model or dict
        A portable file (``.dp``, ``.yaml`` or ``.yml``) or a live NumPy model runs
        the reference calculation. A checkpoint (``.pt``), frozen program
        (``.pt2`` or ``.pte``), live module or serialized model record uses
        PyTorch. A registered model name resolves to its local file.
    head : str, optional
        Task name or alias in a multi-task training checkpoint.
    device : str, optional
        Device for PyTorch execution. Compiled packages retain their target.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        The ASE neighbor list class to produce the neighbor list. If None, the
        neighbor list will be built natively in the model.
    **kwargs : dict
        Keyword arguments.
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
        **kwargs: Any,
    ) -> Self:
        session = open_session(
            model_file,
            auto_batch_size=auto_batch_size,
            neighbor_list=neighbor_list,
            **kwargs,
        )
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
        evaluator.metadata = session.metadata
        return evaluator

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
        field = self.output_def.def_outp.readout()
        if field is None:
            raise ValueError("This head has no frame reduction.")
        return readout_names(field.name, self.output_kind)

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
        **kwargs: Any,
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
            Type indices in model order, shared across frames or with
            shape (nframes, natoms).
        atomic : bool, optional
            Include site contributions and the validity mask.
        output : str or tuple of str, optional
            Select public fields by name irrespective of ``atomic``. For example,
            ``output="energy"`` skips force and virial differentiation on a
            live energy model. A frozen program retains its exported computation.
        request_virial : bool, optional
            Include the frame virial when available. Atomic virials require
            the full cell response regardless of this option.
        hessian : bool, optional
            Add the exact coordinate Hessian to an energy prediction.
            Use ``output="hessian"`` to return only the matrix.
        fparam, aparam : np.ndarray, optional
            Frame parameters have shape (nframes, dim_fparam). Atomic
            parameters have shape (nframes, natoms, dim_aparam). Omit the
            frame axis for shared values. One atomic parameter vector may
            also be shared by every atom.
        **kwargs
            Magnetic models require spin vectors with shape (nframes, natoms, 3).
            Electronic conditioning uses one charge and multiplicity pair
            per frame. A model with a folded charge state accepts a single
            state shared by all frames. Grid density takes Cartesian query
            coordinates in angstrom with shape (nframes, ngrid, 3).

        Returns
        -------
        dict[str, np.ndarray]
            Frame-major predictions with the same axes as the corresponding
            evaluator's tuple interface. For an energy model these include
            ``energy`` in eV, ``force`` in eV/angstrom and ``virial`` in eV.
            A spin model also returns ``force_mag`` and ``mask_mag``.
            A NumPy reference can leave derivative fields unavailable.
            Those fields contain NaNs in the returned arrays.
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
            **kwargs,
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
        **kwargs: Any,
    ) -> np.ndarray:
        """Return the local descriptor for each atom.

        Geometry, element indices and conditioning follow :meth:`predict`.
        The result has shape (nframes, natoms, width). The output precision
        is native by default. Select ``fp32`` or ``fp64`` to convert it.
        This operation requires a checkpoint or an archive containing weights.
        """
        return self.session.eval_embedding(
            coords,
            cells,
            atom_types,
            fparam=fparam,
            aparam=aparam,
            output="descriptor",
            dtype=dtype,
            **kwargs,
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
        **kwargs: Any,
    ) -> np.ndarray:
        """Return the last hidden activation of the fitting network for each atom.

        Geometry, element indices and conditioning follow :meth:`predict`.
        The result has shape (nframes, natoms, width). The output precision
        is native by default. Select ``fp32`` or ``fp64`` to convert it.
        This operation requires a checkpoint or an archive containing weights.
        """
        return self.session.eval_embedding(
            coords,
            cells,
            atom_types,
            fparam=fparam,
            aparam=aparam,
            output="atomic_feature",
            dtype=dtype,
            **kwargs,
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
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute three representations in one forward pass per batch.

        Coordinates, cell vectors, species and conditioning follow
        :meth:`predict`. No force or virial differentiation is required.
        Select ``"fp32"`` (default), ``"fp64"`` or ``"native"`` precision
        with ``dtype``.

        Returns
        -------
        descriptor : np.ndarray
            Local environment with shape (nframes, natoms, dim_descriptor).
        atomic_feature : np.ndarray
            Last fitting hidden layer with shape (nframes, natoms, dim_hidden).
        structural_feature : np.ndarray
            Masked sum of the atomic features with shape (nframes, dim_hidden).
            For a shared fitting network, the output projection of this sum
            gives the total energy before bias.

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
            **kwargs,
        )

    def eval_typeebd(self) -> np.ndarray:
        """Return embeddings in the order of the model's type map.

        Returns
        -------
        np.ndarray
            Learned features with shape (ntypes, embedding_width).

        Raises
        ------
        KeyError
            If the model does not enable type embedding.

        Examples
        --------
        >>> from deepmd.infer import DeepEval
        >>> dp = DeepEval("model.pt")
        >>> dp.eval_typeebd()
        """
        return self.session.eval_typeebd()

    @property
    def has_spin(self) -> bool:
        """Check if the model has spin."""
        return self.session.get_has_spin()

    @property
    def use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model.

        Returns
        -------
        list[bool]
            A list of bool indicating whether each atom type uses spin.
            Empty list if the model does not have spin.
        """
        return self.session.get_use_spin()

    @property
    def has_hessian(self) -> bool:
        """Whether the model returns the energy Hessian by default."""
        return self.session.get_has_hessian()

    @property
    def supports_hessian(self) -> bool:
        """Whether the model can return the energy Hessian on request."""
        return self.session.get_supports_hessian()

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        return self.session.get_model_def_script()

    def get_model_size(self) -> dict:
        """Get model parameter count."""
        return self.session.get_model_size()

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics."""
        return self.session.get_observed_types()

    def get_model(self) -> Any:
        """Return the live model or the program bound to this session."""
        return self.session.get_model()
