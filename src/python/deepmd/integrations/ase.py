# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy, forces, magnetic forces and stress for ASE."""

from __future__ import (
    annotations,
)

import logging
import math
import weakref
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
from deepmd.integrations.single_domain import (
    load_single_model,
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


class DP(Calculator):
    """Evaluate a DeePMD-kit potential on an ASE structure.

    The calculator accepts fully periodic or non-periodic structures.
    Stress is available only for fully periodic structures.

    Parameters
    ----------
    model : str, Path or DeepPot
        Model path, registered name, or an existing predictor. A predictor
        retains its selected head, compilation and neighbor settings.
    label : str, optional
        calculator label, by default "DP"
    type_dict : dict[str, int], optional
        Map chemical symbols to zero-based model type indices. The default
        uses the model's element order.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        Optional ASE neighbor list for bounded neighborhoods.
    head : str, optional
        Branch of a multi-task checkpoint.
    nlist_backend : str, optional
        Neighbor search for bounded neighborhoods.
        The default ``"auto"`` selects an available accelerated search.
        Explicit choices are ``"native"``, ``"vesin"`` and ``"nv"``.
    neighbor_graph_method : str, optional
        Graph search for models with full neighborhoods, by default
        ``"auto"``. Single-frame CUDA inference prefers Vesin. Explicit
        choices are ``"dense"``, ``"ase"``, ``"cell"``, ``"vesin"`` and ``"nv"``.
    neighbor_skin : float, optional
        Vesin candidate-search skin in angstrom, by default 1.0. Set to zero
        to rebuild candidates every step. All searches still use the model's
        exact cutoff for the returned neighbors. Applies to full and bounded
        neighborhoods independently of checkpoint freezing.
    freeze : bool, optional
        Export an eligible full-neighborhood ``.pt`` checkpoint to ``.pt2``
        for single-process inference, by default False. Other models ignore
        this option and are loaded directly. Direct checkpoint inference
        avoids compilation but can be substantially slower on repeated calls.

        Each evaluator keeps a private artifact for its selected head and
        atomically publishes a copy as ``<checkpoint-stem>-ase_single.pt2``
        beside the checkpoint. Concurrent exports replace only the shared
        copy. The export omits the multi-rank communication artifact. DPA4C
        models use compression when supported. Otherwise a warning explains
        why the export remains uncompressed.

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
        head: str | None = None,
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
            self.dp, archive = load_single_model(
                str(model),
                partial(
                    DeepPot,
                    auto_batch_size=False,
                    neighbor_list=neighbor_list,
                    nlist_backend=nlist_backend,
                    neighbor_graph_method=neighbor_graph_method,
                    neighbor_skin=neighbor_skin,
                ),
                head=head,
                freeze=freeze,
                interface="ASE",
                hint="DP(..., freeze=True)",
                logger=log,
            )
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
            self.dp = model
        else:
            raise TypeError(
                f"Expected a model path or DeepPot, got {type(model).__name__}."
            )
        if self.dp.has_spin:
            self.implemented_properties = [
                *self.implemented_properties,
                "magnetic_forces",
                "magnetic_mask",
            ]
        self.type_dict = type_dict or {
            name: i for i, name in enumerate(self.dp.get_type_map())
        }
        self.ignored_changes = {"initial_charges"}
        if not self.dp.has_spin:
            self.ignored_changes.add("initial_magmoms")
        self._snapshot: Atoms | None = None
        self._cell: np.ndarray | None = None
        self._inverse_volume = 0.0
        self._cached_numbers: np.ndarray | None = None
        self._cached_types: np.ndarray | None = None
        self._cached_type_dict: dict[str, int] = {}

    def reset(self) -> None:
        """Clear cached properties and requests observed at fixed geometry."""
        super().reset()
        self._repeated_requests.clear()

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
        if self.type_dict != self._cached_type_dict and "numbers" not in changes:
            changes.append("numbers")
        if not atoms.info and not previous.info:
            return changes
        for name in ("charge_spin", "fparam", "aparam"):
            old, new = previous.info.get(name), atoms.info.get(name)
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
        for name in ("charge_spin", "fparam", "aparam"):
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
        pbc = (self.atoms if atoms is None else atoms).pbc
        periodic_axes = np.count_nonzero(pbc)
        if periodic_axes not in (0, 3):
            raise ValueError(
                "The ASE calculator requires a fully periodic or non-periodic "
                f"structure, got pbc={pbc.tolist()}."
            )
        if atoms is not None:
            self._store_atoms(atoms)

        coord = self.atoms.positions.reshape(1, -1)
        if not periodic_axes:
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
        # ASE asks for one property at a time. Optimizers often request
        # forces after energy, or stress after forces, at the same geometry.
        # Keep these requests together on subsequent steps until reset.
        if not system_changes and self.results:
            self._repeated_requests.update(properties)
        requested = self._repeated_requests.union(properties)
        energy_only = requested <= {"energy", "free_energy"}
        outputs = self.dp.predict(
            coords=coord,
            cells=cell,
            atom_types=atype,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            output="energy" if energy_only else None,
            request_virial="stress" in requested or "virial" in requested,
            # Replacing either snapshot establishes a new input version.
            _input_versions=(atype, cell),
            **spin_inputs,
        )
        self.results.clear()
        self.results["energy"] = outputs["energy"][0, 0]
        # ASE uses free_energy for force-consistent optimization.
        self.results["free_energy"] = self.results["energy"]
        if energy_only:
            return
        self.results["forces"] = outputs["force"][0]
        if self.dp.has_spin:
            self.results["magnetic_forces"] = outputs["force_mag"][0]
            self.results["magnetic_mask"] = outputs["mask_mag"].reshape(-1).astype(bool)
        if "virial" not in outputs:
            return
        virial = outputs["virial"][0].reshape(3, 3)
        self.results["virial"] = virial

        if cell is not None:
            # ASE uses tensile-positive symmetric stress in Voigt order.
            stress = -0.5 * (virial + virial.T) * self._inverse_volume
            self.results["stress"] = stress.flat[[0, 4, 8, 5, 2, 1]]
        elif "stress" in properties:
            raise PropertyNotImplementedError


class SpinFilter(Filter):
    """Relax magnetic moments and optionally atomic positions at fixed cell.

    In joint mode, fmax bounds both maximum vector norms: atomic force in
    eV/angstrom and magnetic force in eV per model spin unit.
    """

    def __init__(self, atoms: Atoms, *, relax_positions: bool = False) -> None:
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
        get_atomic: Callable[..., np.ndarray],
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
