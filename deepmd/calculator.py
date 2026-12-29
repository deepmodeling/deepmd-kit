# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE calculator interface module."""

import logging
import math
import weakref
from contextlib import (
    ExitStack,
)
from copy import (
    deepcopy,
)
from functools import (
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
    Union,
)

import numpy as np
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)

try:
    from ase.filters import (
        Filter,
    )
except ModuleNotFoundError as exc:
    if exc.name != "ase.filters":
        raise
    from ase.constraints import Filter

from deepmd.infer import (
    DeepPot,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from ase import (
        Atoms,
    )
    from ase.neighborlist import (
        NeighborList,
    )

    from deepmd.infer.deep_eval import (
        DeepEvalBackend,
    )

__all__ = ["DP", "SpinFilter"]

log = logging.getLogger(__name__)


def _compress_dpa4c_for_ase(model: Any) -> bool:
    """Select supported DPA4C compression without changing other model families."""
    from deepmd.pt_expt.descriptor.dpa4c import (
        DescrptDPA4C,
    )
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        compression_ineligibility_reason,
    )
    from deepmd.pt_expt.utils.serialization import (
        compressed_export_unsupported_reason,
    )

    parts = model.atomic_model.fused_decomposition()
    if (
        parts is None
        or parts[0] is None
        or not isinstance(parts[0].descriptor, DescrptDPA4C)
    ):
        return False
    reason = compression_ineligibility_reason(parts[0].descriptor)
    if reason is None:
        reason = compressed_export_unsupported_reason(model)
    if reason is None:
        return True
    log.warning(
        "DPA4C compression is unavailable: %s Freezing without compression.", reason
    )
    return False


def _checkpoint_freezer(
    evaluator: "DeepEvalBackend", head: str | None, *, freeze_requested: bool
) -> "Callable[..., None] | None":
    """Select an exporter for the loaded checkpoint's model and head."""
    from deepmd.pt.infer.deep_eval import DeepEval as PTDeepEval
    from deepmd.pt.model.model.sezm_model import (
        SeZMModel,
    )
    from deepmd.pt_expt.infer.deep_eval import DeepEval as PTExptDeepEval

    if isinstance(evaluator, PTDeepEval) and isinstance(
        evaluator.get_model(), SeZMModel
    ):
        from deepmd.pt.entrypoints.freeze_pt2 import (
            freeze_sezm_to_pt2,
        )

        return partial(
            freeze_sezm_to_pt2,
            head=head if evaluator.multi_task else None,
            with_comm=False,
        )
    if (
        isinstance(evaluator, PTExptDeepEval)
        and evaluator.metadata["lower_input_kind"] == "graph"
    ):
        from deepmd.pt_expt.entrypoints.main import (
            freeze,
        )

        # Reuse eager selection: the original argument may be an alias, a
        # case-insensitive name, or None resolved through a Default alias.
        return partial(
            freeze,
            head=evaluator._selected_head,
            lower_kind="graph",
            with_comm=False,
            compress=(
                _compress_dpa4c_for_ase(evaluator._dpmodel)
                if freeze_requested
                else False
            ),
        )
    return None


class DP(Calculator):
    """Implementation of ASE deepmd calculator.

    Implemented properties are `energy`, `forces` and `stress`

    Parameters
    ----------
    model : Union[str, Path]
        path to the model
    label : str, optional
        calculator label, by default "DP"
    type_dict : dict[str, int], optional
        mapping of element types and their numbers, best left None and the calculator
        will infer this information from model, by default None
    neighbor_list : ase.neighborlist.NeighborList, optional
        The neighbor list object. If None, then build the native neighbor list.
    head : Union[str, None], optional
        a specific model branch choosing from pretrained model, by default None
    nlist_backend : str, optional
        Neighbor search for models using the extended-coordinate input schema.
        The default ``"auto"`` selects an available accelerated search.
    neighbor_graph_method : str, optional
        Graph search for PT-expt graph models or PT SeZM/DPA4, by default
        ``"auto"``. Single-frame CUDA inference prefers Vesin. PT-expt graph
        models also accept ``"dense"``, ``"ase"``, ``"cell"``, ``"vesin"``,
        and ``"nv"``; SeZM edge-vector inputs accept ``"vesin"`` and ``"nv"``.
    neighbor_skin : float, optional
        Vesin candidate-search skin in angstrom, by default 1.0. Set to zero
        to rebuild candidates every step. All searches still use the model's
        exact cutoff for the returned neighbors. Applies to both graph and
        extended-coordinate inference, independently of checkpoint freezing.
    freeze : bool, optional
        Export an eligible ``.pt`` checkpoint to ``.pt2`` for inference,
        by default False.
        Supports PT DPA4/SeZM and graph-eligible PT-expt models. Each call
        retains a private artifact for its evaluator's lifetime and atomically
        publishes a copy as ``<checkpoint-stem>-ase_single.pt2`` beside the
        checkpoint. Concurrent processes retain their own selected model heads;
        the last publication replaces the shared copy. Export uses the
        backend's freeze-time kernel policy and omits the
        multi-rank communication artifact. DPA4C models are also compressed
        when their configuration supports it; otherwise a warning explains
        why the export remains uncompressed. Other models ignore this option
        and are loaded directly. Direct checkpoint inference for supported
        models can be substantially slower; False is intended for debugging
        without the compilation overhead.

    Examples
    --------
    Compute potential energy

    >>> from ase import Atoms
    >>> from deepmd.tf.calculator import DP
    >>> water = Atoms('H2O',
    >>>             positions=[(0.7601, 1.9270, 1),
    >>>                        (1.9575, 1, 1),
    >>>                        (1., 1., 1.)],
    >>>             cell=[100, 100, 100],
    >>>             calculator=DP(model="frozen_model.pb"))
    >>> print(water.get_potential_energy())
    >>> print(water.get_forces())

    Run BFGS structure optimization

    >>> from ase.optimize import BFGS
    >>> dyn = BFGS(water)
    >>> dyn.run(fmax=1e-6)
    >>> print(water.get_positions())
    """

    name = "DP"
    _model_info_keys = ("fparam", "aparam", "charge_spin")
    implemented_properties: ClassVar[list[str]] = [
        "energy",
        "free_energy",
        "forces",
        "virial",
        "stress",
    ]

    def __init__(
        self,
        model: Union[str, "Path"],
        label: str = "DP",
        type_dict: dict[str, int] | None = None,
        neighbor_list: Optional["NeighborList"] = None,
        head: str | None = None,
        nlist_backend: str = "auto",
        freeze: bool = False,
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 1.0,
        **kwargs: Any,
    ) -> None:
        Calculator.__init__(self, label=label, **kwargs)
        if not math.isfinite(neighbor_skin) or neighbor_skin < 0:
            raise ValueError(
                f"neighbor_skin must be finite and non-negative, got {neighbor_skin}"
            )
        model_path = Path(model).resolve()
        self.dp = DeepPot(
            str(model_path),
            neighbor_list=neighbor_list,
            head=head,
            nlist_backend=nlist_backend,
            neighbor_graph_method=neighbor_graph_method,
            neighbor_skin=neighbor_skin,
        )
        freezer = (
            _checkpoint_freezer(self.dp.deep_eval, head, freeze_requested=freeze)
            if model_path.suffix == ".pt"
            else None
        )
        if freezer is not None and freeze:
            output = model_path.with_name(f"{model_path.stem}-ase_single.pt2")
            # Release the eager model before the exporter constructs its model.
            self.dp.close()
            del self.dp
            log.info("Freezing ASE checkpoint %s to %s", model_path, output)
            with ExitStack() as cleanup:
                temporary = TemporaryDirectory(
                    prefix=f".{model_path.stem}-ase-", dir=model_path.parent
                )
                cleanup.callback(temporary.cleanup)
                private = Path(temporary.name) / output.name
                freezer(str(model_path), str(private))
                self.dp = DeepPot(
                    str(private),
                    neighbor_list=neighbor_list,
                    nlist_backend=nlist_backend,
                    neighbor_graph_method=neighbor_graph_method,
                    neighbor_skin=neighbor_skin,
                )
                # A separate inode keeps later writes to the public artifact
                # from changing the file reopened by evaluator serialization.
                publication = Path(temporary.name) / "publish.pt2"
                copyfile(private, publication)
                publication.replace(output)
                weakref.finalize(self.dp.deep_eval, temporary.cleanup)
                cleanup.pop_all()
        elif freezer is not None:
            log.warning(
                "ASE inference directly from a .pt checkpoint can be SUBSTANTIALLY "
                "slower than a frozen .pt2 model. Use DP(..., freeze=True), or "
                "freeze the checkpoint manually and load the .pt2 file. "
                "freeze=False is intended for debugging and similar short runs "
                "that avoid the upfront compilation overhead."
            )
        if self.dp.has_spin:
            self.implemented_properties = [
                *self.implemented_properties,
                "magnetic_forces",
                "magnetic_mask",
            ]
        if type_dict:
            self.type_dict = type_dict
        else:
            self.type_dict = dict(
                zip(self.dp.get_type_map(), range(self.dp.get_ntypes()), strict=True)
            )
        self._cached_numbers: np.ndarray | None = None
        self._cached_types: np.ndarray | None = None
        self._cached_type_dict: dict[str, int] = {}
        self._cached_model_info: dict[str, Any] = {}

    def reset(self) -> None:
        """Clear cached atoms, results, and model-input snapshots."""
        super().reset()
        self._cached_model_info = {}

    def get_atoms(self) -> "Atoms":
        """Return a copy of the cached atoms with detached model inputs."""
        atoms = super().get_atoms()
        # ASE's Atoms.copy() copies info shallowly, so detach tracked model
        # inputs before returning to keep caller edits from mutating self.atoms.
        for key in self._model_info_keys:
            if key in atoms.info:
                atoms.info[key] = deepcopy(atoms.info[key])
        return atoms

    def check_state(self, atoms: "Atoms", tol: float = 1e-15) -> list[str]:
        """Include DeePMD inputs that ASE does not track in its cache."""
        changes = super().check_state(atoms, tol=tol)
        if self.atoms is not None:
            for key in self._model_info_keys:
                if key in self._cached_model_info or key in atoms.info:
                    if not np.array_equal(
                        self._cached_model_info.get(key), atoms.info.get(key)
                    ):
                        changes.append(key)
            if self.type_dict != self._cached_type_dict:
                changes.append("type_dict")
        return changes

    def calculate(
        self,
        atoms: Optional["Atoms"] = None,
        properties: list[str] = ["energy", "forces", "virial"],
        system_changes: list[str] = all_changes,
    ) -> None:
        """Run calculation with deepmd model.

        Parameters
        ----------
        atoms : Optional[Atoms], optional
            atoms object to run the calculation on, by default None
        properties : list[str], optional
            unused, only for function signature compatibility,
            by default ["energy", "forces", "stress"]
        system_changes : list[str], optional
            unused, only for function signature compatibility, by default all_changes
        """
        if atoms is not None:
            self.atoms = atoms.copy()
        # ASE copies the info dict shallowly. Detach the consumed model inputs
        # on self.atoms and keep a separate private snapshot for check_state()
        # so in-place edits via the caller, get_atoms(), or self.atoms.copy()
        # cannot mutate the cached baseline.
        self._cached_model_info = {}
        for key in self._model_info_keys:
            if key in self.atoms.info:
                value = deepcopy(self.atoms.info[key])
                self.atoms.info[key] = value
                self._cached_model_info[key] = deepcopy(value)

        coord = self.atoms.get_positions().reshape([1, -1])
        if sum(self.atoms.get_pbc()) > 0:
            cell = self.atoms.get_cell().reshape([1, -1])
        else:
            cell = None
        numbers = self.atoms.numbers
        if (
            not np.array_equal(numbers, self._cached_numbers)
            or self.type_dict != self._cached_type_dict
        ):
            self._cached_types = np.fromiter(
                (
                    self.type_dict[symbol]
                    for symbol in self.atoms.get_chemical_symbols()
                ),
                dtype=np.int32,
                count=len(numbers),
            )
            self._cached_numbers = numbers.copy()
            self._cached_type_dict = self.type_dict.copy()
        atype = self._cached_types

        fparam = self.atoms.info.get("fparam", None)
        aparam = self.atoms.info.get("aparam", None)
        charge_spin = self.atoms.info.get("charge_spin", None)
        spin_inputs = {}
        if self.dp.has_spin:
            moments = self.atoms.get_initial_magnetic_moments()
            if moments.shape != (len(self.atoms), 3):
                raise ValueError(
                    "Set one three-component initial magnetic moment per atom."
                )
            spin_inputs["spin"] = moments[None, ...]
        outputs = self.dp.eval(
            coords=coord,
            cells=cell,
            atom_types=atype,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            **spin_inputs,
        )
        e, f, v = outputs[:3]
        if self.dp.has_spin:
            magnetic_forces, magnetic_mask = outputs[3:5]
            self.results["magnetic_forces"] = magnetic_forces[0]
            self.results["magnetic_mask"] = magnetic_mask.reshape(-1).astype(bool)
        self.results["energy"] = e[0][0]
        # see https://gitlab.com/ase/ase/-/merge_requests/2485
        self.results["free_energy"] = e[0][0]
        self.results["forces"] = f[0]
        virial = v[0].reshape(3, 3)
        self.results["virial"] = virial

        # convert virial into stress for lattice relaxation
        if cell is not None:
            # the usual convention (tensile stress is positive)
            # stress = -virial / volume
            # ASE represents Cauchy stress as a symmetric tensor.  Reshape the
            # flat model output before transposing; ``.T`` on the original
            # one-dimensional virial array would otherwise be a no-op.
            stress = -0.5 * (virial + virial.T) / atoms.get_volume()
            # Voigt notation
            self.results["stress"] = stress.flat[[0, 4, 8, 5, 2, 1]]
        elif "stress" in properties:
            raise PropertyNotImplementedError
        else:
            pass


class SpinFilter(Filter):
    """Relax magnetic moments and optionally atomic positions at fixed cell.

    In joint mode, fmax bounds both maximum vector norms: atomic force in
    eV/angstrom and magnetic force in eV per model spin unit.
    """

    def __init__(self, atoms: "Atoms", *, relax_positions: bool = False) -> None:
        if "magnetic_mask" not in getattr(atoms.calc, "implemented_properties", ()):
            raise ValueError("SpinFilter requires a spin-aware calculator.")
        mask = atoms.calc.get_property("magnetic_mask", atoms)
        if not np.any(mask):
            raise ValueError("The model marks no atoms in this structure as magnetic.")
        super().__init__(atoms, mask=mask)
        self._ncoords = len(atoms) if relax_positions else 0

    def __len__(self) -> int:
        return self._ncoords + super().__len__()

    def _pack(
        self,
        get_atomic: "Callable[..., np.ndarray]",
        magnetic: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        if self._ncoords:
            return np.concatenate((get_atomic(**kwargs), magnetic))
        return magnetic

    def get_positions(self) -> np.ndarray:
        moments = self.atoms.get_initial_magnetic_moments()[self.index]
        return self._pack(self.atoms.get_positions, moments)

    def set_positions(self, positions: np.ndarray, **kwargs: Any) -> None:
        if self._ncoords:
            self.atoms.set_positions(positions[: self._ncoords], **kwargs)
        moments = self.atoms.get_initial_magnetic_moments()
        moments[self.index] = positions[self._ncoords :]
        self.atoms.set_initial_magnetic_moments(moments)

    positions = property(get_positions, set_positions)

    def get_forces(self, **kwargs: Any) -> np.ndarray:
        magnetic = self.atoms.calc.get_property("magnetic_forces", self.atoms)
        return self._pack(self.atoms.get_forces, magnetic[self.index], **kwargs)
