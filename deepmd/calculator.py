# SPDX-License-Identifier: LGPL-3.0-or-later
"""ASE calculator interface module."""

import logging
import math
from functools import (
    partial,
)
from pathlib import (
    Path,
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
    equal,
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
from deepmd.infer.deep_eval import (
    freeze_single_artifact,
    warn_unfrozen_checkpoint,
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


def _checkpoint_freezer(
    evaluator: "DeepEvalBackend", head: str | None, *, freeze_requested: bool
) -> "Callable[..., list[str]] | None":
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
            export_sezm_to_pt2,
        )

        return partial(
            export_sezm_to_pt2,
            head=head if evaluator.multi_task else None,
            with_comm=False,
        )
    if isinstance(evaluator, PTExptDeepEval):
        return evaluator.graph_freezer(freeze_requested)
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
            auto_batch_size=False,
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
            self.dp = freeze_single_artifact(
                str(model_path),
                freezer,
                lambda path: DeepPot(
                    path,
                    auto_batch_size=False,
                    neighbor_list=neighbor_list,
                    nlist_backend=nlist_backend,
                    neighbor_graph_method=neighbor_graph_method,
                    neighbor_skin=neighbor_skin,
                ),
                owner=lambda dp: dp.deep_eval,
                publish_path=output,
                prefix=f".{model_path.stem}-ase-",
            )
        elif freezer is not None:
            warn_unfrozen_checkpoint(log, "ASE", "DP(..., freeze=True)")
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
        self.ignored_changes = {"initial_charges"}
        if not self.dp.has_spin:
            self.ignored_changes.add("initial_magmoms")
        self._snapshot: Atoms | None = None
        self._cell: np.ndarray | None = None
        self._inverse_volume = 0.0
        self._cached_numbers: np.ndarray | None = None
        self._cached_types: np.ndarray | None = None
        self._cached_type_dict: dict[str, int] = {}

    def check_state(self, atoms: "Atoms", tol: float = 1e-15) -> list[str]:
        """Compare the physical inputs, including frame and atomic parameters."""
        previous = self.atoms
        if previous is None:
            return all_changes.copy()
        changes = []
        for name in all_changes:
            if name in self.ignored_changes:
                continue
            if name in ("pbc", "cell"):
                old, new = getattr(previous, name), getattr(atoms, name)
            else:
                old, new = previous.arrays.get(name), atoms.arrays.get(name)
            if old is new or np.array_equal(old, new):
                continue
            if (
                old is None
                or new is None
                or old.shape != new.shape
                or (
                    np.size(old)
                    and abs(
                        float(np.asarray(old).flat[0]) - float(np.asarray(new).flat[0])
                    )
                    > tol
                )
                or not equal(old, new, atol=tol)
            ):
                changes.append(name)
        if self.type_dict != self._cached_type_dict and "numbers" not in changes:
            changes.append("numbers")
        if not atoms.info and not previous.info:
            return changes
        for name in ("charge_spin", "fparam", "aparam"):
            old, new = previous.info.get(name), atoms.info.get(name)
            if old is not new and not np.array_equal(old, new):
                changes.append(name)
        return changes

    def _store_atoms(self, atoms: "Atoms") -> None:
        """Keep an independent ASE snapshot when get_property clears self.atoms."""
        saved = self._snapshot
        if (
            saved is None
            or type(saved) is not type(atoms)
            or len(saved) != len(atoms)
            or atoms.constraints
            or saved.constraints
        ):
            saved = atoms.copy()
            self._snapshot = saved
        elif saved is not atoms:
            saved.cell[:] = atoms.cell
            saved.pbc = atoms.pbc
            saved.set_celldisp(atoms.get_celldisp())
            saved.info = atoms.info.copy()
            for key in saved.arrays.keys() - atoms.arrays.keys():
                del saved.arrays[key]
            for key, value in atoms.arrays.items():
                buf = saved.arrays.get(key)
                if buf is None or buf.shape != value.shape or buf.dtype != value.dtype:
                    saved.arrays[key] = value.copy()
                else:
                    np.copyto(buf, value)
        self._copy_parameters(saved)
        self.atoms = saved

    @staticmethod
    def _copy_parameters(atoms: "Atoms") -> None:
        # Atoms.copy shares the values of its info dictionary.
        for name in ("charge_spin", "fparam", "aparam"):
            if atoms.info.get(name) is not None:
                atoms.info[name] = np.array(atoms.info[name], copy=True)

    def get_atoms(self) -> "Atoms":
        """Return an independent copy including all physical frame parameters."""
        atoms = super().get_atoms()
        self._copy_parameters(atoms)
        return atoms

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
            self._store_atoms(atoms)

        coord = self.atoms.positions.reshape(1, -1)
        if not self.atoms.pbc.any():
            self._cell = None
        elif self._cell is None or not np.array_equal(self._cell, self.atoms.cell):
            self._inverse_volume = 1.0 / self.atoms.get_volume()
            self._cell = self.atoms.cell.array.copy()
        cell = self._cell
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
            # Replacing either snapshot establishes a new input version.
            _input_versions=(atype, cell),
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
            stress = -0.5 * (virial + virial.T) * self._inverse_volume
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
