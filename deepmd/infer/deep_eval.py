# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
import weakref
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Callable,
)
from contextlib import (
    ExitStack,
)
from functools import (
    cached_property,
    partial,
)
from pathlib import (
    Path,
)
from shutil import (
    copyfile,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Optional,
    TypeVar,
)

import numpy as np
from typing_extensions import (
    Self,
)

from deepmd.backend.backend import (
    Backend,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.infer.batch_size import (
    AutoBatchSize,
)
from deepmd.pretrained.registry import (
    resolve_model_source,
)
from deepmd.utils.bibliography import (
    log_citations,
)

if TYPE_CHECKING:
    import ase.neighborlist

_LoadedT = TypeVar("_LoadedT")


def load_single_model(
    source: Any,
    loader: Callable[..., _LoadedT],
    select_freezer: Callable[[_LoadedT], Callable[[str], list[str]] | None],
    *,
    head: str | int | None,
    freeze: bool,
    interface: str,
    hint: str,
    logger: logging.Logger,
    owner: Callable[[_LoadedT], object] | None = None,
    source_path: Path | None = None,
    report_citations: bool = True,
) -> _LoadedT:
    """Load one model head and optionally publish its single-domain export.

    The eager load determines the resolved head and export capability. Each
    frozen evaluator owns a private file until its final reference expires.
    The published copy is replaced atomically only after a successful load.
    A portable source can supply its original path alongside live weights.
    """
    loaded = loader(source, head=head)
    if isinstance(source, str) and not source.endswith(".pt"):
        return loaded
    freezer = select_freezer(loaded)
    if freezer is None:
        return loaded
    if not freeze:
        if isinstance(source, str):
            warn_unfrozen_checkpoint(logger, interface, hint)
        return loaded

    loaded.close()
    del loaded
    if isinstance(source, str):
        source_path = Path(source).resolve()
    suffix = interface.lower()
    publish_path = None
    prefix = f".dp-{suffix}-"
    if source_path is not None:
        publish_path = source_path.with_name(f"{source_path.stem}-{suffix}_single.pt2")
        prefix = f".{source_path.stem}-{suffix}-"
        logger.info(
            "Freezing %s checkpoint %s to %s", interface, source_path, publish_path
        )
    with ExitStack() as cleanup:
        if publish_path is not None:
            temporary = TemporaryDirectory(prefix=prefix, dir=publish_path.parent)
            name = publish_path.name
        else:
            temporary = TemporaryDirectory(prefix=prefix)
            name = "model.pt2"
        cleanup.callback(temporary.cleanup)
        private = Path(temporary.name) / name
        keys = freezer(str(private))
        loaded = loader(str(private))
        if publish_path is not None:
            # A separate inode protects the evaluator's private archive
            # from later writes to the published file.
            publication = Path(temporary.name) / "publish.pt2"
            copyfile(private, publication)
            publication.replace(publish_path)
        target = loaded if owner is None else owner(loaded)
        weakref.finalize(target, temporary.cleanup)
        cleanup.pop_all()
        if report_citations:
            log_citations(keys)
        return loaded


def warn_unfrozen_checkpoint(
    logger: logging.Logger,
    interface: str,
    hint: str,
) -> None:
    """Log a performance warning when running a ``.pt`` checkpoint directly."""
    logger.warning(
        "%s inference directly from a .pt checkpoint can be SUBSTANTIALLY "
        "slower than a frozen .pt2 model. Use %s, or "
        "freeze the checkpoint manually and load the .pt2 file. "
        "freeze=False is intended for debugging and similar short runs "
        "that avoid the upfront compilation overhead.",
        interface,
        hint,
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
        read-only broadcast views so compatible backends can slice batches
        without allocating the shared parameters for the whole trajectory.

    Returns
    -------
    normalized_fparam : np.ndarray or None
        Frame parameters with shape ``(nframes, dim_fparam)`` when provided.
    normalized_aparam : np.ndarray or None
        Atomic parameters with shape ``(nframes, natoms, dim_aparam)`` when
        provided. The public wrapper may subsequently flatten the last two
        axes to preserve its historical backend ABI.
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
    """Share the frame and site axes of public and backend inputs."""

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
    def _expande_atype(atype: np.ndarray, nframes: int, mixed_type: bool) -> np.ndarray:
        if mixed_type:
            return atype
        row = atype.reshape(1, -1)
        return row if nframes == 1 else np.tile(row, (nframes, 1))


class DeepEvalBackend(_InputLayout, ABC):
    """Low-level Deep Evaluator interface.

    Each backend implements the operations used by the high-level evaluator.

    Parameters
    ----------
    model_file : Path
        The name of the frozen model file.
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

    # A backend that binds output tensors during construction must receive
    # the concrete wrapper's schema in its constructor.
    _supports_late_output_def: ClassVar[bool] = False
    _checkpoint_path: str | None = None

    _OUTDEF_DP2BACKEND: ClassVar[dict] = {
        "energy": "atom_energy",
        "energy_redu": "energy",
        "population": "population",
        "energy_derv_r": "force",
        "energy_derv_r_mag": "force_mag",
        "energy_derv_c": "atom_virial",
        "energy_derv_c_mag": "atom_virial_mag",
        "energy_derv_c_redu": "virial",
        "energy_derv_c_mag_redu": "virial_mag",
        "polar": "polar",
        "polar_redu": "global_polar",
        "polar_derv_r": "force",
        "polar_derv_c": "atom_virial",
        "polar_derv_c_redu": "virial",
        "dipole": "dipole",
        "dipole_redu": "global_dipole",
        "dipole_derv_r": "force",
        "dipole_derv_c": "atom_virial",
        "dipole_derv_c_redu": "virial",
        "dos": "atom_dos",
        "dos_redu": "dos",
        "mask_mag": "mask_mag",
        "mask": "mask",
        # old models in v1
        "global_polar": "global_polar",
        "wfc": "wfc",
        "energy_derv_r_derv_r": "hessian",
    }

    auto_batch_size: AutoBatchSize | None = None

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

    def _get_request_defs(self, atomic: bool) -> list[OutputVariableDef]:
        """Select the outputs of the requested resolution."""
        return self._request_defs[atomic]

    @staticmethod
    def _needs_atomic_virial(request_defs: list[OutputVariableDef]) -> bool:
        """Only the site derivative requires the atomic virial Jacobian."""
        return any(d.category == OutputVariableCategory.DERV_C for d in request_defs)

    def _get_output_shape(
        self, odef: OutputVariableDef, nframes: int, natoms: int
    ) -> list[int]:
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

    # Exact names take precedence for properties named "polar".
    _RAW_ALIASES: ClassVar[dict[str, str]] = {
        "polar": "polarizability",
        "polar_redu": "polarizability_redu",
    }

    @staticmethod
    def _output_array(value: Any) -> np.ndarray:
        """Materialize one requested prediction as a host array."""
        return np.asarray(value)

    def _collect_outputs(
        self,
        result: dict,
        request_defs: list[OutputVariableDef],
        keys: tuple[str | None, ...] | None,
        nframes: int,
        natoms: int,
    ) -> tuple[np.ndarray, ...]:
        """Return requested model outputs with the public frame and atom axes."""
        outputs = []
        for i, d in enumerate(request_defs):
            key = d.name if keys is None else keys[i]
            if keys is None and key not in result:
                key = self._RAW_ALIASES.get(d.name)
            shape = self._get_output_shape(d, nframes, natoms)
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
        """Normalize frame and atomic parameters before the batcher slices them."""
        types = np.asarray(atom_types, dtype=np.int32, order="C")
        positions = np.asarray(coords, order="C")
        natoms, nframes = self._get_natoms_and_nframes(positions, types)
        positions = positions.reshape(nframes, natoms, 3)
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

    @abstractmethod
    def __init__(
        self,
        model_file: str,
        output_def: ModelOutputDef,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        **kwargs: Any,
    ) -> None:
        pass

    def close(self) -> None:
        """Release resources held by the backend.

        The base implementation does nothing. Backends that hold persistent
        resources (such as a TensorFlow session) should override it.
        """

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def __new__(cls, model_file: str, *args: object, **kwargs: object) -> Self:
        if cls is DeepEvalBackend:
            checkpoint = None
            if str(model_file).endswith(".pt"):
                from deepmd.pt_expt.checkpoint import (
                    CheckpointPath,
                )

                checkpoint = CheckpointPath(model_file)
            backend = Backend.detect_backend_by_model(checkpoint or model_file)
            evaluator = super().__new__(backend().deep_eval)
            evaluator._checkpoint_path = checkpoint
            return evaluator
        return super().__new__(cls)

    def _take_checkpoint(self, model_file: str) -> dict[str, Any]:
        """Transfer the probed model state to a PyTorch evaluator exactly once."""
        from deepmd.pt_expt.checkpoint import (
            CheckpointPath,
        )

        source = self._checkpoint_path or model_file
        self._checkpoint_path = None
        return CheckpointPath.load(source)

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
        """Evaluate the energy, force and virial by using this DP.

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
        atomic
            Calculate the atomic energy and virial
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
        **kwargs
            Other parameters

        Returns
        -------
        output_dict : dict
            The output of the evaluation. The keys are the names of the output
            variables, and the values are the corresponding output arrays.
        """

    @abstractmethod
    def get_rcut(self) -> float:
        """Get the cutoff radius of this model."""

    @abstractmethod
    def get_ntypes(self) -> int:
        """Get the number of atom types of this model."""

    @abstractmethod
    def get_type_map(self) -> list[str]:
        """Get the type map (element name of the atom types) of this model."""

    @abstractmethod
    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this DP."""

    def has_default_fparam(self) -> bool:
        """Check if the model has default frame parameters."""
        return False

    def has_chg_spin_ebd(self) -> bool:
        """Check if the model has charge spin embedding."""
        return False

    def has_default_chg_spin(self) -> bool:
        """Check if the model has default charge_spin values."""
        return False

    @abstractmethod
    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this DP."""

    def eval_descriptor(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        efield: np.ndarray | None = None,
        mixed_type: bool = False,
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
        efield
            The external field on atoms.
            The array should be of size nframes x natoms x 3
        mixed_type
            Whether to perform the mixed_type mode.
            If True, the input data has the mixed_type format (see doc/model/train_se_atten.md),
            in which frames in a system may have different natoms_vec(s), with the same nloc.

        Returns
        -------
        descriptor
            Descriptors.
        """
        raise NotImplementedError

    def eval_fitting_last_layer(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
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

        Returns
        -------
        fitting
            Fitting output before last layer.
        """
        raise NotImplementedError

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        dtype: str = "fp32",
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the descriptor, atomic feature, and structural feature.

        A single forward pass produces all three embeddings without force or
        virial autograd.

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
        dtype
            Output dtype: ``"fp32"``, ``"fp64"``, or ``"native"``.

        Returns
        -------
        descriptor
            The per-atom descriptor, of size nframes x natoms x dim_descriptor.
        atomic_feature
            The per-atom last hidden activation, of size
            nframes x natoms x dim_hidden.
        structural_feature
            The per-structure pooled feature, of size nframes x dim_hidden.
        """
        raise NotImplementedError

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
        """
        raise NotImplementedError

    def _check_mixed_types(self, atom_types: np.ndarray) -> bool:
        """Check if atom types of all frames are the same.

        Traditional descriptors like se_e2_a requires all the frames to
        have the same atom types.

        Parameters
        ----------
        atom_types : np.ndarray
            The atom types of all frames, in shape nframes * natoms.
        """
        if np.count_nonzero(atom_types[0] == -1) > 0:
            # assume mixed_types if there are virtual types, even when
            # the atom types of all frames are the same
            return False
        return np.all(np.equal(atom_types, atom_types[0])).item()

    @property
    @abstractmethod
    def model_type(self) -> type["DeepEval"]:
        """The evaluator of the model type."""

    @abstractmethod
    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """

    def get_numb_dos(self) -> int:
        """Get the number of DOS."""
        raise NotImplementedError

    def get_has_efield(self) -> bool:
        """Check if the model has efield."""
        return False

    def get_has_spin(self) -> bool:
        """Check if the model has spin atom types."""
        return False

    def get_use_spin(self) -> list[bool]:
        """Get the per-type spin usage of this model.

        Returns
        -------
        list[bool]
            A list of bool indicating whether each atom type uses spin.
            Empty list if the model does not have spin.
        """
        return []

    def get_has_hessian(self) -> bool:
        """Whether the model returns the energy Hessian by default."""
        return False

    def get_supports_hessian(self) -> bool:
        """Whether a request for the energy Hessian can be satisfied."""
        return self.get_has_hessian()

    def get_var_name(self) -> str:
        """Get the name of the fitting property (property models only)."""
        model = self.get_model()
        # artifact boundary: get_model() may return a loaded SavedModel
        if hasattr(model, "get_var_name"):
            return model.get_var_name()
        raise NotImplementedError

    def get_task_dim(self) -> int:
        """Get the output dimension of the property (property models only)."""
        model = self.get_model()
        # artifact boundary: get_model() may return a loaded SavedModel
        if hasattr(model, "get_task_dim"):
            return model.get_task_dim()
        raise NotImplementedError

    def get_intensive(self) -> bool:
        """Whether the property is intensive (property models only)."""
        model = self.get_model()
        # artifact boundary: get_model() may return a loaded SavedModel
        if hasattr(model, "get_intensive"):
            return model.get_intensive()
        raise NotImplementedError

    @abstractmethod
    def get_ntypes_spin(self) -> int:
        """Get the number of spin atom types of this model. Only used in old implement."""

    def get_model_def_script(self) -> dict:
        """Get model definition script."""
        raise NotImplementedError("Not implemented in this backend.")

    def get_model_size(self) -> dict:
        """Get model parameter count."""
        raise NotImplementedError("Not implemented in this backend.")

    def get_observed_types(self) -> dict:
        """Get observed types (elements) of the model during data statistics."""
        raise NotImplementedError("Not implemented in this backend.")

    @abstractmethod
    def get_model(self) -> Any:
        """Get the model module implemented by the deep learning framework.

        For PyTorch, this returns the nn.Module. For Paddle, this returns
        the paddle.nn.Layer. For TensorFlow, this returns the graph.
        For dpmodel, this returns the BaseModel.

        Returns
        -------
        model
            The model module implemented by the deep learning framework.
        """

    def graph_freezer(
        self, freeze_requested: bool
    ) -> Callable[[str], list[str]] | None:
        """Return a single-domain exporter for the selected head, if supported.

        When only probing eligibility, the caller does not invoke the exporter.
        A requested export must retain its weights after the evaluator closes.
        """
        return None

    def serialize(self) -> dict[str, Any]:
        """Serialize the loaded model as a model tree.

        Most in-tree backends return the lossless, weight-bearing ``model``
        subtree from the serialized file payload. Backends that cannot recover a
        lossless tree may override this method to document and implement their
        narrower behavior.

        Returns
        -------
        dict
            Serialized model tree that can be consumed by ``Node.deserialize``.
        """
        model = self.get_model()
        if hasattr(model, "serialize"):
            return model.serialize()
        raise NotImplementedError(
            f"{type(self).__name__} does not implement serialize(), and its "
            "model object has no serialize() method."
        )


class FeatureEvaluator(DeepEvalBackend):
    """Evaluate descriptor and fitting features on backends with embedding support."""

    def eval_descriptor(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return the descriptor of each atom in native precision."""
        return self._eval_feature(
            "descriptor",
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            **kwargs,
        )

    def eval_fitting_last_layer(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return the last hidden fitting activation of each atom."""
        return self._eval_feature(
            "fitting_last_layer",
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            charge_spin,
            **kwargs,
        )

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        dtype: str = "fp32",
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return descriptors, atomic features and their per-frame sums."""
        if dtype not in ("fp32", "fp64", "native"):
            raise ValueError("dtype must be one of 'fp32', 'fp64', or 'native'.")
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        charge_spin = self._prepare_embedding(nf, charge_spin)
        return self._eval_func(self._eval_embedding, nf, na)(
            coords, cells, atom_types, fparam, aparam, charge_spin, dtype
        )

    @abstractmethod
    def _prepare_embedding(
        self, nframes: int, charge_spin: np.ndarray | None
    ) -> np.ndarray | None:
        """Check model support and return the conditions to split across batches."""

    @abstractmethod
    def _eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        dtype: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the three features for a single batch."""

    @abstractmethod
    def _eval_feature(
        self,
        feature: str,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate an individual feature using the model's supported interface."""


def _cast_output_dtype(array: np.ndarray, dtype: str) -> np.ndarray:
    """Cast a backend evaluation output to the requested output dtype.

    The cast is performed in this backend-agnostic wrapper so every backend
    shares identical ``--dtype`` behavior: the backend always returns its
    native precision, and this high-level API decides the emitted dtype.

    Parameters
    ----------
    array
        The array returned by a backend evaluation.
    dtype
        Output dtype: ``"fp32"``, ``"fp64"``, or ``"native"``. ``"native"``
        leaves the backend precision unchanged.

    Returns
    -------
    np.ndarray
        The array cast to the requested precision.
    """
    if dtype == "native":
        return array
    if dtype == "fp32":
        return array.astype(np.float32)
    if dtype == "fp64":
        return array.astype(np.float64)
    raise ValueError(f"Unknown dtype {dtype!r}; expected 'fp32', 'fp64', or 'native'.")


class DeepEval(_InputLayout, ABC):
    """High-level Deep Evaluator interface.

    The specific DeepEval, such as DeepPot and DeepTensor, should inherit
    from this class. This class provides a high-level interface on the top
    of the low-level interface.

    Parameters
    ----------
    model_file : Path
        The name of the frozen model file.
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

    _detected_backend: DeepEvalBackend | None = None

    def __new__(cls, model_file: str, *args: object, **kwargs: object) -> Self:
        source = resolve_model_source(str(model_file))
        if cls is DeepEval:
            deep_eval = DeepEvalBackend(
                source,
                ModelOutputDef(FittingOutputDef([])),
                *args,
                **kwargs,
            )
            wrapper = super().__new__(deep_eval.model_type)
            if deep_eval._supports_late_output_def:
                wrapper._detected_backend = deep_eval
            else:
                deep_eval.close()
        else:
            wrapper = super().__new__(cls)
        wrapper.model_file = source
        return wrapper

    def __init__(
        self,
        model_file: str,
        *args: Any,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: Optional["ase.neighborlist.NewPrimitiveNeighborList"] = None,
        **kwargs: Any,
    ) -> None:
        if self._detected_backend is None:
            self.deep_eval = DeepEvalBackend(
                self.model_file,
                self.output_def,
                *args,
                auto_batch_size=auto_batch_size,
                neighbor_list=neighbor_list,
                **kwargs,
            )
        else:
            self.deep_eval = self._detected_backend
            self._detected_backend = None
            self.deep_eval.output_def = self.output_def
        if self.deep_eval.get_has_spin():
            self.deep_eval.output_def = getattr(
                self, "output_def_mag", self.deep_eval.output_def
            )
        elif self.deep_eval.get_has_hessian():
            self.deep_eval.output_def = getattr(
                self, "output_def_hessian", self.deep_eval.output_def
            )

    def close(self) -> None:
        """Close the underlying backend evaluator, releasing its resources."""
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
        """Serialize the loaded model as a model tree.

        Most backends return the lossless, weight-bearing ``model`` subtree from
        the serialized file payload. JAX ``.savedmodel`` inputs are the known
        exception: they are reconstructed from the model definition script and
        therefore do not preserve trained weights.
        """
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
        efield
            The external field on atoms.
            The array should be of size nframes x natoms x 3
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
        (
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            nframes,
            natoms,
        ) = self._standard_input(coords, cells, atom_types, fparam, aparam, mixed_type)
        descriptor = self.deep_eval.eval_descriptor(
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
        efield
            The external field on atoms.
            The array should be of size nframes x natoms x 3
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
        (
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            nframes,
            natoms,
        ) = self._standard_input(coords, cells, atom_types, fparam, aparam, mixed_type)
        fitting = self.deep_eval.eval_fitting_last_layer(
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
            Keyword arguments of the backend, such as ``charge_spin``, the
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
        (
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            nframes,
            natoms,
        ) = self._standard_input(coords, cells, atom_types, fparam, aparam, mixed_type)
        return self.deep_eval.eval_embedding(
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

        See Also
        --------
        deepmd.tf.utils.type_embed.TypeEmbedNet : The type embedding network.

        Examples
        --------
        Get the output of type embedding network of `graph.pb`:

        >>> from deepmd.infer import DeepPotential
        >>> dp = DeepPotential("graph.pb")
        >>> dp.eval_typeebd()
        """
        return self.deep_eval.eval_typeebd()

    def _standard_input(
        self,
        coords: np.ndarray | list,
        cells: np.ndarray | list | None,
        atom_types: np.ndarray | list,
        fparam: np.ndarray | list | None,
        aparam: np.ndarray | list | None,
        mixed_type: bool,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        coords = np.asarray(coords)
        if cells is not None:
            cells = np.asarray(cells)
        atom_types = np.asarray(atom_types, dtype=np.int32)
        if fparam is not None:
            fparam = np.ascontiguousarray(fparam)
        if aparam is not None:
            aparam = np.ascontiguousarray(aparam)
        natoms, nframes = self._get_natoms_and_nframes(coords, atom_types)
        atom_types = self._expande_atype(atom_types, nframes, mixed_type)
        coords = coords.reshape(nframes, natoms, 3)
        if cells is not None:
            cells = cells.reshape(nframes, 3, 3)
        fparam, aparam = _standardize_fparam_aparam(
            fparam,
            aparam,
            nframes,
            natoms,
            self.get_dim_fparam(),
            self.get_dim_aparam(),
        )
        if aparam is not None:
            # Preserve the historical flattened backend ABI used by the public
            # wrapper; backend adapters normalize it back to frame-major 3-D.
            aparam = aparam.reshape(nframes, natoms * self.get_dim_aparam())
        return coords, cells, atom_types, fparam, aparam, nframes, natoms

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
    def has_efield(self) -> bool:
        """Check if the model has efield."""
        return self.deep_eval.get_has_efield()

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
        """Get the number of spin atom types of this model. Only used in old implement."""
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
        """Get the model module implemented by the deep learning framework.

        For PyTorch, this returns the nn.Module. For Paddle, this returns
        the paddle.nn.Layer. For TensorFlow, this returns the graph.
        For dpmodel, this returns the BaseModel.

        Returns
        -------
        model
            The model module implemented by the deep learning framework.
        """
        return self.deep_eval.get_model()
