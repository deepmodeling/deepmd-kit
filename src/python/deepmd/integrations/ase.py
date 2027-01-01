# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy, forces, magnetic forces and stress for ASE."""

from __future__ import (
    annotations,
)

import logging
import math
import weakref
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

import numpy as np
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
    equal,
)
from ase.outputs import (
    Properties,
    all_outputs,
)

try:
    from ase.filters import (
        Filter,
    )
except ModuleNotFoundError as exc:
    if exc.name != "ase.filters":
        raise
    from ase.constraints import Filter

from deepmd.dpmodel.charge_state import (
    charge_state_values,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.integrations import (
    check_type_index,
)
from deepmd.integrations.single_domain import (
    open_single_model,
)
from deepmd.pretrained import (
    resolve_model_path,
)
from deepmd.virial import (
    stress_from_virial,
    symmetric_part,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from ase import (
        Atoms,
    )
    from ase.neighborlist import (
        NewPrimitiveNeighborList,
    )

__all__ = ["DP", "SpinFilter"]

log = logging.getLogger(__name__)

_INFO_INPUTS = ("charge_spin", "fparam", "aparam")
_PROPERTY_OUTPUTS: dict[str, str] = {
    "energy": "energy",
    "free_energy": "energy",
    "forces": "force",
    "virial": "virial",
    "stress": "virial",
    "magnetic_forces": "force_mag",
    "magnetic_mask": "mask_mag",
}


def _atomic_parameters(atoms: Atoms) -> np.ndarray | None:
    """Use the per-atom array that ASE slices together with positions."""
    values = atoms.arrays.get("aparam")
    provided = atoms.info.get("aparam")
    if values is None:
        return None if provided is None else np.asarray(provided)
    if provided is not None:
        raise ValueError("Set aparam in either atoms.arrays or atoms.info, not both.")
    # ASE defines the leading axis as the atom axis, even for scalar rows.
    if values.ndim == 1:
        return values[:, None]
    if values.ndim != 2:
        raise ValueError(f"Expected aparam rows with shape (N, D), got {values.shape}.")
    return values


class DP(Calculator):
    """Evaluate a DeePMD-kit potential on an ASE structure.

    The calculator accepts fully periodic or non-periodic structures.
    Stress is available only for fully periodic structures. Use a PyTorch
    checkpoint or program for forces and stress. Portable files use the
    NumPy reference. Call ``calc.reset()`` after editing live model weights.

    Supply ``charge_spin`` and ``fparam`` in ``atoms.info``. Use
    ``atoms.set_array("aparam", values)`` for atomic parameters that follow
    atoms when sliced. An ``atoms.info["aparam"]`` entry must already match
    the current atom order. Spin models take one three-component initial
    magnetic moment per atom.

    Parameters
    ----------
    model : str, Path or DeepPot
        Model path or an existing predictor. A predictor
        retains its selected head, compilation and neighbor settings.
    label : str, optional
        calculator label, by default "DP"
    type_dict : dict[str, int], optional
        Map chemical symbols to zero-based model type indices. The default
        uses the model's element order.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        Optional ASE neighbor list for bounded neighborhoods.
    head : str or 0, optional
        Name of a multi-task branch or 0 for the first branch.
    nlist_backend : str, optional
        Neighbor search for bounded neighborhoods.
        The default ``"auto"`` selects an available accelerated search.
        Explicit choices are ``"native"``, ``"vesin"`` and ``"nv"``.
    neighbor_graph_method : str, optional
        Graph search for models with full neighborhoods, by default
        ``"auto"``. Single-frame CUDA inference prefers Vesin. Explicit
        choices are ``"dense"``, ``"ase"``, ``"cell"``, ``"vesin"`` and ``"nv"``.
    neighbor_skin : float, optional
        Additional search radius in ångströms, by default 1.0. Searches
        that support caching can reuse candidate pairs between steps.
        Set this value to zero to disable reuse. The model cutoff stays fixed.
    freeze : bool, optional
        Export an eligible full-neighborhood ``.pt`` checkpoint to ``.pt2``
        for single-process inference. The default, False, skips the export
        step. Other models load directly regardless of this option.

        Each evaluator keeps a private copy for its selected head. The
        export replaces ``<checkpoint-stem>-ase_single.pt2`` beside the
        checkpoint without affecting any private copies. For a symbolic
        link, the link supplies the output directory and stem. The package omits
        the separate communication program and uses DPA4C compression when
        supported.

    Examples
    --------
    Compute potential energy

    >>> from ase import Atoms
    >>> from deepmd.integrations.ase import DP
    >>> water = Atoms(
    ...     "H2O",
    ...     positions=[(0.7601, 1.9270, 1), (1.9575, 1, 1), (1, 1, 1)],
    ... )
    >>> water.calc = DP(model="model.pt2")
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
        model: str | Path | DeepPot,
        label: str = "DP",
        type_dict: dict[str, int] | None = None,
        neighbor_list: NewPrimitiveNeighborList | None = None,
        head: str | Literal[0] | None = None,
        nlist_backend: str = "auto",
        freeze: bool = False,
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 1.0,
        **kwargs: Any,
    ) -> None:
        self._repeated_requests: set[str] = set()
        super().__init__(label=label, **kwargs)
        if not math.isfinite(neighbor_skin) or neighbor_skin < 0:
            raise ValueError(
                f"neighbor_skin must be finite and non-negative, got {neighbor_skin}"
            )
        if isinstance(model, (str, Path)):
            with open_single_model(
                Path(resolve_model_path(model)),
                head=head,
                freeze=freeze,
                interface="ASE",
                hint="DP(..., freeze=True)",
                logger=log,
                neighbor_list=neighbor_list,
                nlist_backend=nlist_backend,
                neighbor_graph_method=neighbor_graph_method,
                neighbor_skin=neighbor_skin,
            ) as (potential, archive):
                self._bind(potential, type_dict)
                if archive is not None:
                    weakref.finalize(self.dp.session, archive.directory.cleanup)
        elif isinstance(model, DeepPot):
            if (
                head is not None
                or freeze
                or neighbor_list is not None
                or nlist_backend != "auto"
                or neighbor_graph_method != "auto"
                or neighbor_skin != 1.0
            ):
                raise ValueError(
                    "Pass a model path to configure the head, freezing or neighbor "
                    "search. An existing DeepPot retains its own settings."
                )
            self._bind(model, type_dict)
        else:
            raise TypeError(
                f"Expected a model path or DeepPot, got {type(model).__name__}."
            )

    def _bind(self, potential: DeepPot, type_dict: dict[str, int] | None) -> None:
        self.dp = potential
        available = self.dp.available_outputs
        self.implemented_properties = [
            prop for prop, key in _PROPERTY_OUTPUTS.items() if key in available
        ]
        # A single pullback supplies both atomic and magnetic forces.
        self._force_outputs = tuple(
            key
            for key in ("energy", "force", "force_mag", "mask_mag")
            if key in available
        )
        if type_dict:
            ntypes = potential.get_ntypes()
            for index in type_dict.values():
                check_type_index(index, ntypes)
            self.type_dict = type_dict
        else:
            self.type_dict = {
                name: i for i, name in enumerate(potential.get_type_map())
            }
        self.ignored_changes = {"initial_charges"}
        if not self.dp.has_spin:
            self.ignored_changes.add("initial_magmoms")
        self._snapshot: Atoms | None = None
        self._cell: np.ndarray | None = None
        self._volume = 0.0
        self._cached_numbers: np.ndarray | None = None
        self._cached_types: np.ndarray | None = None
        self._cached_type_dict: dict[str, int] = {}

    def reset(self) -> None:
        """Clear cached properties and requests observed at fixed geometry."""
        super().reset()
        self._repeated_requests.clear()

    def _same_type_map(self) -> bool:
        """Distinguish integer indices from equal-valued floats and booleans."""
        cached = self._cached_type_dict
        return self.type_dict.keys() == cached.keys() and all(
            type(index) is type(cached[name]) and index == cached[name]
            for name, index in self.type_dict.items()
        )

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> Any:
        """Check the type map even when ASE requests the stored structure."""
        if atoms is None and not self._same_type_map():
            atoms = self.atoms
        return super().get_property(name, atoms, allow_calculation)

    def export_properties(self) -> Properties:
        """Export ASE fields while retaining DeePMD extensions in results."""
        return Properties(
            {key: value for key, value in self.results.items() if key in all_outputs}
        )

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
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
        if not self._same_type_map() and "numbers" not in changes:
            changes.append("numbers")
        for name in _INFO_INPUTS:
            if name == "aparam":
                old, new = _atomic_parameters(previous), _atomic_parameters(atoms)
            else:
                old, new = previous.info.get(name), atoms.info.get(name)
            if name == "charge_spin" and old is not None and new is not None:
                new = charge_state_values(new)
            if old is not new and not np.array_equal(old, new):
                changes.append(name)
        return changes

    def _store_atoms(self, atoms: Atoms) -> None:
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
    def _copy_parameters(atoms: Atoms) -> None:
        # Atoms.copy shares the values of its info dictionary.
        for name in _INFO_INPUTS:
            if atoms.info.get(name) is not None:
                atoms.info[name] = np.array(atoms.info[name], copy=True)

    def get_atoms(self) -> Atoms:
        """Return an independent copy including all physical frame parameters."""
        atoms = super().get_atoms()
        self._copy_parameters(atoms)
        return atoms

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] = ["energy", "forces", "virial"],
        system_changes: list[str] = all_changes,
    ) -> None:
        """Evaluate one structure and cache the requested ASE properties.

        Parameters
        ----------
        atoms : Atoms, optional
            atoms object to run the calculation on, by default None
        properties : list[str], optional
            Energy alone skips derivatives on a live model. A force request
            also caches the energy. Stress and virial need a lattice derivative.
        system_changes : list[str], optional
            Changes relative to the previous evaluation. Properties requested
            successively at fixed geometry are evaluated together on later steps.
        """
        # Align self.atoms with the owner of self.results before any failure path
        # can raise, including when ASE's get_property pre-populates self.atoms.
        if atoms is not None:
            if not self.results:
                self.atoms = None
            elif self._snapshot is not None:
                self.atoms = self._snapshot

        unsupported = [
            name for name in properties if name not in self.implemented_properties
        ]
        if unsupported:
            raise PropertyNotImplementedError(
                f"{unsupported[0]} property not implemented"
            )

        target = self.atoms if atoms is None else atoms
        if target is None:
            raise ValueError("Supply atoms before requesting calculator properties.")
        pbc = target.pbc
        periodic_axes = np.count_nonzero(pbc)
        if periodic_axes not in (0, 3):
            raise ValueError(
                "The ASE calculator requires a fully periodic or non-periodic "
                f"structure, got pbc={pbc.tolist()}."
            )
        if not periodic_axes and "stress" in properties:
            raise PropertyNotImplementedError(
                "Stress is only available for fully periodic structures."
            )

        spin = None
        if self.dp.has_spin:
            moments = target.get_initial_magnetic_moments()
            if moments.shape != (len(target), 3):
                raise ValueError(
                    "Set one three-component initial magnetic moment per atom."
                )
            spin = moments[None, ...]

        coord = target.positions.reshape(1, -1)
        if not periodic_axes:
            cell = None
            volume = 0.0
        elif self._cell is not None and np.array_equal(self._cell, target.cell.array):
            cell = self._cell
            volume = self._volume
        else:
            volume = 0.0
            cell = target.cell.array.copy()

        numbers = target.numbers
        if (
            self._cached_types is not None
            and np.array_equal(numbers, self._cached_numbers)
            and self._same_type_map()
        ):
            atype = self._cached_types
        else:
            ntypes = self.dp.get_ntypes()
            for index in self.type_dict.values():
                check_type_index(index, ntypes)
            atype = np.fromiter(
                (self.type_dict[symbol] for symbol in target.get_chemical_symbols()),
                dtype=np.int32,
                count=len(numbers),
            )

        # ASE asks for one property at a time. Optimizers often request
        # forces after energy, or stress after forces, at the same geometry.
        # Keep these requests together on subsequent steps until reset.
        requested = self._repeated_requests.union(properties)
        if not periodic_axes:
            requested.discard("stress")
        if requested <= {"energy", "free_energy", "magnetic_mask"}:
            output = (
                ("energy", "mask_mag") if "magnetic_mask" in requested else ("energy",)
            )
        elif "stress" in requested or "virial" in requested:
            output = (*self._force_outputs, "virial")
            if cell is not None and not volume:
                volume = target.get_volume()
                if not math.isfinite(volume) or volume <= 0:
                    raise ValueError("Stress requires a finite, nonzero cell volume.")
        else:
            output = self._force_outputs
        outputs = self.dp.predict(
            coords=coord,
            cells=cell,
            atom_types=atype,
            output=output,
            charge_spin=target.info.get("charge_spin"),
            fparam=target.info.get("fparam"),
            aparam=_atomic_parameters(target),
            spin=spin,
        )

        energy = outputs["energy"][0, 0]
        results: dict[str, Any] = {
            "energy": energy,
            # ASE uses free_energy for force-consistent optimization.
            "free_energy": energy,
        }
        if "force" in outputs:
            results["forces"] = outputs["force"][0]
        if "force_mag" in outputs:
            results["magnetic_forces"] = outputs["force_mag"][0]
        if "mask_mag" in outputs:
            results["magnetic_mask"] = outputs["mask_mag"].reshape(-1).astype(bool)
        if "virial" in outputs:
            virial = outputs["virial"][0].reshape(3, 3)
            results["virial"] = virial
            if cell is not None:
                stress = stress_from_virial(symmetric_part(virial), volume)
                results["stress"] = stress.flat[[0, 4, 8, 5, 2, 1]]

        if not system_changes and self.results:
            self._repeated_requests.update(properties)
        self._cell = cell
        self._volume = volume
        if atype is not self._cached_types:
            self._cached_types = atype
            self._cached_numbers = numbers.copy()
            self._cached_type_dict = self.type_dict.copy()
        self._store_atoms(target)
        self.results = results


class SpinFilter(Filter):
    """Relax magnetic moments and optionally atomic positions at fixed cell.

    In joint mode, fmax bounds both maximum vector norms: atomic force in
    eV/angstrom and magnetic force in eV per model spin unit. Rebuild the
    filter and optimizer whenever the set of magnetic atoms changes.
    """

    def __init__(self, atoms: Atoms, *, relax_positions: bool = False) -> None:
        implemented = set(getattr(atoms.calc, "implemented_properties", ()))
        required = {"magnetic_mask", "magnetic_forces"}
        if relax_positions:
            required.add("forces")
        if not required <= implemented:
            raise ValueError(
                "SpinFilter requires a spin-aware calculator with derivative support."
            )
        mask = atoms.calc.get_property("magnetic_mask", atoms)
        if not np.any(mask):
            raise ValueError("The model marks no atoms in this structure as magnetic.")
        super().__init__(atoms, mask=mask)
        self._ncoords = len(atoms) if relax_positions else 0
        self._numbers = atoms.numbers.copy()
        self._cell = atoms.cell.copy()

    def __len__(self) -> int:
        return self._ncoords + super().__len__()

    def _pack(
        self,
        get_atomic: Callable[..., np.ndarray],
        magnetic: np.ndarray,
        **kwargs: Any,
    ) -> np.ndarray:
        if self._ncoords:
            return np.concatenate((get_atomic(**kwargs), magnetic))
        return magnetic

    def _check_active_atoms(self) -> None:
        if not np.array_equal(self.atoms.numbers, self._numbers):
            raise ValueError(
                "The atomic order changed. Rebuild the SpinFilter and optimizer."
            )
        if not np.array_equal(self.atoms.cell, self._cell):
            raise ValueError("The cell changed. Rebuild the SpinFilter and optimizer.")
        mask = self.atoms.calc.get_property("magnetic_mask", self.atoms)
        if not np.array_equal(mask, self.index):
            raise ValueError(
                "The magnetic atoms changed. Rebuild the SpinFilter and optimizer."
            )

    def get_positions(self) -> np.ndarray:
        self._check_active_atoms()
        moments = self.atoms.get_initial_magnetic_moments()[self.index]
        return self._pack(self.atoms.get_positions, moments)

    def set_positions(self, positions: np.ndarray, **kwargs: Any) -> None:
        self._check_active_atoms()
        if self._ncoords:
            self.atoms.set_positions(positions[: self._ncoords], **kwargs)
        moments = self.atoms.get_initial_magnetic_moments()
        moments[self.index] = positions[self._ncoords :]
        self.atoms.set_initial_magnetic_moments(moments)

    positions = property(get_positions, set_positions)

    def get_forces(self, **kwargs: Any) -> np.ndarray:
        self._check_active_atoms()
        magnetic = self.atoms.calc.get_property("magnetic_forces", self.atoms)
        return self._pack(self.atoms.get_forces, magnetic[self.index], **kwargs)
