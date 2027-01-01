# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy, forces, magnetic forces and stress for ASE."""

from __future__ import (
    annotations,
)

import math
import weakref
from contextlib import (
    ExitStack,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
from ase.calculators.calculator import (
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)
from ase.calculators.singlepoint import (
    SinglePointCalculator,
)
from ase.filters import (
    Filter,
)
from ase.neighborlist import (
    NewPrimitiveNeighborList,
)
from ase.outputs import (
    Properties,
    all_outputs,
)

from deepmd import (
    infer,
)
from deepmd.dpmodel.charge_state import (
    charge_state_values,
)
from deepmd.integrations import (
    POTENTIAL_OUTPUTS,
    check_potential_outputs,
    check_type_index,
)
from deepmd.integrations.freeze import (
    freeze_potential,
)
from deepmd.structures import (
    AtomicFrames,
)
from deepmd.virial import (
    stress_from_virial,
    symmetric_part,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )
    from pathlib import (
        Path,
    )

    import torch
    from ase import (
        Atoms,
    )

    from deepmd.deploy.freezer import (
        Artifact,
    )
    from deepmd.infer.session import (
        Prepared,
    )
    from deepmd.quantities import (
        ModelOutputs,
    )

__all__ = ["DP", "SpinFilter"]

_INFO_INPUTS = ("charge_spin", "fparam", "aparam")
_PROPERTY_OUTPUTS = {
    "energy": "energy",
    "free_energy": "energy",
    "forces": "force",
    "virial": "virial",
    "stress": "virial",
    "magnetic_forces": "force_mag",
    "magnetic_mask": "force_mag",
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


def _conditions(atoms: Atoms) -> dict[str, np.ndarray]:
    conditions = {}
    if (value := atoms.info.get("charge_spin")) is not None:
        conditions["charge_spin"] = charge_state_values(value)
    if (value := atoms.info.get("fparam")) is not None:
        conditions["fparam"] = np.asarray(value)
    if (value := _atomic_parameters(atoms)) is not None:
        conditions["aparam"] = value
    return conditions


class DP(Calculator):
    """Evaluate a single periodic or open structure using a DeePMD potential.

    Supply ``charge_spin`` and ``fparam`` in ``atoms.info``. Use
    ``atoms.set_array("aparam", values)`` for atomic parameters that follow
    atoms when sliced. An ``atoms.info["aparam"]`` entry must already match
    the current atom order. Spin models take a three-component initial
    magnetic moment per atom in μB.

    Parameters
    ----------
    model : str, Path, torch.nn.Module or Session
        Checkpoint, deployed program, selected model or borrowed session.
    label : str, optional
        ASE calculator label.
    type_dict : dict[str, int], optional
        Map symbols to zero-based model indices. Defaults to the model type map.
    task : str, optional
        Task to select. Named checkpoints require explicit selection for freezing.
    device : str or torch.device, optional
        Device for inference and, when requested, freezing.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        Dedicated list for Cartesian positions. The calculator updates
        search coverage and both directions of each pair. The list controls
        its own skin.
    neighbor_skin : float, optional
        Extra candidate search radius in Å on supporting targets.
    freeze : bool, optional
        Generate and use a deployment program from a source model.
    destination : str or Path, optional
        Deployment output path. Required for freezing an in-memory source.
        File sources default to a sibling with the suffix ``-ase_single.pt2``
        and the selected task name where applicable.
    dynamic_charge_spin : bool, optional
        Require the deployed program to accept changing electronic states.
        This excludes tables fixed to one charge and multiplicity.
    atoms : ase.Atoms, optional
        Initial structure to attach to this calculator.
    directory : str or Path, optional
        ASE working directory.
    """

    name = "DP"

    def __init__(
        self,
        model: str | Path | torch.nn.Module | infer.Session,
        label: str = "DP",
        type_dict: dict[str, int] | None = None,
        *,
        task: str | None = None,
        device: str | torch.device | None = None,
        neighbor_list: NewPrimitiveNeighborList | None = None,
        neighbor_skin: float = 0.0,
        freeze: bool = False,
        destination: str | Path | None = None,
        dynamic_charge_spin: bool = False,
        atoms: Atoms | None = None,
        directory: str | Path = ".",
    ) -> None:
        super().__init__(label=label, directory=directory)
        self.neighbor_list = neighbor_list
        if neighbor_list is not None:
            if neighbor_skin or not isinstance(neighbor_list, NewPrimitiveNeighborList):
                raise ValueError(
                    "Use an ASE NewPrimitiveNeighborList with its own skin."
                )
            if not math.isfinite(neighbor_list.skin) or neighbor_list.skin < 0:
                raise ValueError(
                    "The ASE neighbor list requires a finite nonnegative skin."
                )
        self._snapshot: Atoms | None = None
        self._cached_type_dict: dict[str, int] = {}
        self._cached_numbers: np.ndarray | None = None
        self._cached_types: np.ndarray | None = None
        self.artifact: Artifact | None = None
        if (destination is not None or dynamic_charge_spin) and not freeze:
            raise ValueError("Deployment options require freeze=True.")
        if isinstance(model, infer.Session):
            if task is not None or device is not None or neighbor_skin or freeze:
                raise ValueError(
                    "A borrowed session retains its task, device and search."
                )
            self._bind(model, type_dict)
        else:
            with ExitStack() as owned:
                if freeze:

                    def accept(staged: Artifact) -> None:
                        session = infer.open_session(
                            staged.path,
                            expected=staged.identity,
                            device=device,
                            neighbor_skin=neighbor_skin,
                        )
                        self._bind(owned.enter_context(session), type_dict)
                        if neighbor_list is None:
                            session.prepare(outputs=self._outputs)
                        else:
                            self._with_neighbors(self._outputs)

                    self.artifact = freeze_potential(
                        model,
                        destination,
                        task=task,
                        host="ase",
                        candidates=neighbor_skin > 0 or neighbor_list is not None,
                        device=device,
                        accept=accept,
                        dynamic_charge_spin=dynamic_charge_spin,
                    )
                else:
                    session = infer.open_session(
                        model, task=task, device=device, neighbor_skin=neighbor_skin
                    )
                    self._bind(owned.enter_context(session), type_dict)
                weakref.finalize(self, owned.pop_all().close)
        if atoms is not None:
            atoms.calc = self

    def _bind(self, session: infer.Session, type_dict: dict[str, int] | None) -> None:
        self._session = session
        if self.neighbor_list is not None and session.has_virtual_sites:
            raise ValueError(
                "Use a model-managed search to cover displaced virtual sites."
            )
        self._outputs = tuple(
            name
            for name, spec in POTENTIAL_OUTPUTS.items()
            if session.output_specs.get(name) == spec
        )
        if "energy" not in self._outputs:
            raise ValueError("An ASE potential must provide scalar energies in eV.")
        self.implemented_properties = [
            prop for prop, name in _PROPERTY_OUTPUTS.items() if name in self._outputs
        ]
        self.type_dict = (
            {name: index for index, name in enumerate(session.type_map)}
            if type_dict is None
            else type_dict.copy()
        )
        for value in self.type_dict.values():
            check_type_index(value, len(session.type_map))
        self.ignored_changes = {"initial_charges"}
        if "spin" not in session.input_specs:
            self.ignored_changes.add("initial_magmoms")

    @property
    def session(self) -> infer.Session:
        """The selected task and device for this calculator."""
        return self._session

    def reset(self) -> None:
        """Discard committed properties and their physical inputs."""
        super().reset()
        self._snapshot = None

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
        """Check the map and borrowed weights even for the stored structure."""
        if atoms is None and (self.session.borrowed or not self._same_type_map()):
            atoms = self.atoms
        return super().get_property(name, atoms, allow_calculation)

    def export_properties(self) -> Properties:
        """Expose ASE properties while retaining DeePMD extensions in results."""
        return Properties({k: v for k, v in self.results.items() if k in all_outputs})

    def check_state(self, atoms: Atoms, tol: float = 1e-15) -> list[str]:
        """Compare geometry, model indices, magnetic moments and conditions."""
        if self.atoms is None:
            return all_changes.copy()
        changes = super().check_state(atoms, tol)
        if not self._same_type_map() and "numbers" not in changes:
            changes.append("numbers")
        previous, current = _conditions(self.atoms), _conditions(atoms)
        for name in _INFO_INPUTS:
            if not np.array_equal(previous.get(name), current.get(name)):
                changes.append(name)
        # A borrowed model's buffers may change without a version counter.
        if self.session.borrowed:
            changes.append("model")
        return changes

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

    def _frames(self, atoms: Atoms, periodic: bool) -> AtomicFrames:
        if (
            self._cached_types is None
            or not self._same_type_map()
            or not np.array_equal(self._cached_numbers, atoms.numbers)
        ):
            for index in self.type_dict.values():
                check_type_index(index, len(self.session.type_map))
            types = np.fromiter(
                (self.type_dict[name] for name in atoms.get_chemical_symbols()),
                dtype=np.int64,
                count=len(atoms),
            )
        else:
            types = self._cached_types
        conditions = _conditions(atoms)
        if "spin" in self.session.input_specs:
            moments = atoms.get_initial_magnetic_moments()
            if moments.shape != (len(atoms), 3):
                raise ValueError(
                    "Set one three-component initial magnetic moment per atom."
                )
            conditions["spin"] = moments
        return AtomicFrames(
            atoms.positions,
            types,
            type_map=self.session.type_map,
            cell=atoms.cell.array if periodic else None,
            pbc=periodic,
            conditions=conditions,
        )

    def _with_neighbors(self, outputs: tuple[str, ...]) -> Prepared:
        from deepmd.execution import (
            Target,
        )

        return self.session.prepare(
            outputs=outputs, target=Target(self.session.device, "candidates")
        )

    def _predict(self, frames: AtomicFrames, names: tuple[str, ...]) -> ModelOutputs:
        if self.neighbor_list is None:
            return self.session.predict(frames, outputs=names)

        import torch

        from deepmd.device import (
            host_tensor,
        )
        from deepmd.dpmodel.neighbor.graph.ase_builder import (
            ase_candidates,
        )
        from deepmd.infer.arrays import (
            HostResults,
            bind_frames,
            device_frames,
        )

        session = self.session
        evaluate = self._with_neighbors(names)
        unknown = frames.conditions.keys() - session.input_specs.keys()
        if unknown:
            raise ValueError(f"Unknown model conditions {sorted(unknown)}")
        frames = bind_frames(
            frames,
            session.type_map,
            evaluate.frame_requirements,
            session.default_values.get,
        )
        precision = np.float64 if session.precision == torch.float64 else np.float32
        centers, sources, _, shifts, _ = ase_candidates(
            self.neighbor_list,
            frames.positions.astype(precision, copy=False),
            frames.atom_types,
            None if frames.cell is None else frames.cell.astype(precision, copy=False),
            session.cutoff,
        )
        counts = np.bincount(centers, minlength=len(frames.positions))
        offsets = np.r_[0, counts.cumsum()]
        result = evaluate(
            device_frames(
                frames,
                frames.pbc,
                session.device,
                session.precision,
                evaluate.frame_requirements.conditions,
            ),
            offsets=host_tensor(offsets, device=session.device, dtype=torch.int64),
            source=host_tensor(sources, device=session.device, dtype=torch.int64),
            image_shifts=host_tensor(shifts, device=session.device, dtype=torch.int64),
        )
        host = HostResults(frames)
        host.put(slice(0, 1), result)
        return host.result()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy", "forces", "virial"),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        """Evaluate and commit a complete set of properties for one structure."""
        # ASE can prepopulate self.atoms before a missing property is evaluated.
        # Until the whole request succeeds, keep the owner of the current results.
        self.atoms = self._snapshot if self.results else None
        target = self.atoms if atoms is None else atoms
        if target is None:
            raise ValueError("Supply atoms before requesting calculator properties.")
        for name in properties:
            if name not in self.implemented_properties:
                raise PropertyNotImplementedError(f"{name} property not implemented")
        periodic = bool(target.pbc.all())
        if not periodic and target.pbc.any():
            raise ValueError("ASE requires a fully periodic or non-periodic structure.")
        if not periodic and "stress" in properties:
            raise PropertyNotImplementedError(
                "Stress requires a fully periodic structure."
            )

        frames = self._frames(target, periodic)
        required = {_PROPERTY_OUTPUTS[prop] for prop in properties}
        names = tuple(name for name in self._outputs if name in required)
        result = self._predict(frames, names)
        check_potential_outputs(result, names)
        values = _properties(result, target)
        if not system_changes and not self.session.borrowed:
            values = self.results | values
        snapshot = target.copy()
        self._copy_parameters(snapshot)
        if frames.atom_types is not self._cached_types:
            self._cached_types = frames.atom_types
            self._cached_numbers = target.numbers.copy()
            self._cached_type_dict = self.type_dict.copy()
        self.atoms = self._snapshot = snapshot
        self.results = values


def _properties(result: ModelOutputs, atoms: Atoms) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if "energy" in result:
        values["energy"] = values["free_energy"] = result["energy"][0]
    if "force" in result:
        values["forces"] = result["force"][0]
    if "force_mag" in result:
        mask = result.valid("force_mag")[0]
        values["magnetic_mask"] = mask
        values["magnetic_forces"] = np.where(mask[:, None], result["force_mag"][0], 0)
    if "virial" in result:
        virial = result["virial"][0]
        values["virial"] = virial
        if atoms.pbc.all():
            volume = atoms.get_volume()
            if not math.isfinite(volume) or volume <= 0:
                raise ValueError("Stress requires a finite, nonzero cell volume.")
            stress = stress_from_virial(symmetric_part(virial), volume)
            values["stress"] = stress.flat[[0, 4, 8, 5, 2, 1]]
    return values


class SpinFilter(Filter):
    """Relax magnetic moments and optionally atomic positions at fixed cell.

    In joint mode, fmax bounds both maximum vector norms: atomic force in
    eV/angstrom and magnetic force in eV/μB. Rebuild the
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

    def _active_results(self) -> dict[str, Any]:
        """Read one calculation for the active rows and both force arrays."""
        if not np.array_equal(self.atoms.numbers, self._numbers):
            raise ValueError(
                "The atomic order changed. Rebuild the SpinFilter and optimizer."
            )
        if not np.array_equal(self.atoms.cell, self._cell):
            raise ValueError("The cell changed. Rebuild the SpinFilter and optimizer.")
        calc = self.atoms.calc
        names = ("magnetic_mask", "magnetic_forces")
        if self._ncoords:
            names += ("forces",)
        if calc.calculation_required(self.atoms, names):
            calc.calculate(self.atoms, properties=names)
        mask = calc.results["magnetic_mask"]
        if not np.array_equal(mask, self.index):
            raise ValueError(
                "The magnetic atoms changed. Rebuild the SpinFilter and optimizer."
            )

        return calc.results

    def get_positions(self) -> np.ndarray:
        self._active_results()
        moments = self.atoms.get_initial_magnetic_moments()[self.index]
        if self._ncoords:
            return np.concatenate((self.atoms.get_positions(), moments))
        return moments

    def set_positions(self, positions: np.ndarray, **kwargs: Any) -> None:
        self._active_results()
        if self._ncoords:
            self.atoms.set_positions(positions[: self._ncoords], **kwargs)
        moments = self.atoms.get_initial_magnetic_moments()
        moments[self.index] = positions[self._ncoords :]
        self.atoms.set_initial_magnetic_moments(moments)

    positions = property(get_positions, set_positions)

    def get_forces(self, apply_constraint: bool = True, md: bool = False) -> np.ndarray:
        results = self._active_results()
        magnetic = results["magnetic_forces"][self.index]
        if not self._ncoords:
            return magnetic
        forces = results["forces"]
        if self.atoms.constraints and apply_constraint:
            # ASE applies position constraints to a force snapshot. Asking the
            # live calculator again could mix two evaluations of borrowed weights.
            snapshot = self.atoms.copy()
            snapshot.calc = SinglePointCalculator(snapshot, forces=forces)
            forces = snapshot.get_forces(md=md)
        return np.concatenate((forces, magnetic))
