# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-neighborhood potentials for independent NVIDIA ALCHEMI systems."""

from __future__ import (
    annotations,
)

from contextlib import (
    ExitStack,
)
from numbers import (
    Integral,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import numpy as np
import torch
from nvalchemi.data import (
    AtomicData,
    Batch,
)
from nvalchemi.models.base import (
    BaseModelMixin,
    ModelConfig,
    NeighborConfig,
    NeighborListFormat,
)
from torch import (
    nn,
)

from deepmd import (
    execution,
    infer,
)
from deepmd.atomistic.cell import (
    cell_volume,
)
from deepmd.atomistic.charge_state import (
    validate_charge_state,
)
from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
    atomic_number,
)
from deepmd.atomistic.frames import (
    check_type_index,
)
from deepmd.atomistic.virial import (
    stress_from_virial,
    symmetric_part,
)
from deepmd.integrations.potential.freeze import (
    freeze_potential,
)
from deepmd.integrations.potential.outputs import (
    POTENTIAL_OUTPUTS,
)

from .matrix import (
    OUTPUT_FIELDS,
    BatchViews,
    check_view,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from nvalchemi.distributed import (
        DomainConfig,
        MLIPSpec,
    )
    from nvalchemi.distributed.config import (
        StrategyKind,
    )
    from nvalchemi.distributed.ops import (
        DistributedContext,
    )
    from nvalchemi.hooks import (
        NeighborListHook,
    )

    from deepmd.atomistic.quantities import (
        ModelOutputs,
    )
    from deepmd.deploy.freezer import (
        Artifact,
    )

_INDEX_DTYPES = (torch.int32, torch.int64)
_POSITION_DTYPES = (torch.float32, torch.float64)


def _prefix(value: torch.Tensor, length: int) -> torch.Tensor:
    return value if value.shape[0] == length else value[:length]


def _field(batch: Batch, name: str, length: int) -> torch.Tensor | None:
    value = getattr(batch, name, None)
    return None if value is None else _prefix(value, length)


def _parameter_rows(
    value: Sequence[float] | torch.Tensor,
    key: str,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Keep the component axis intact when interpreting packed inputs."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise ValueError(f"Expected real numeric {key}, got {value.dtype}")
        tensor = value.to(device=device, dtype=torch.float64)
    else:
        from deepmd.tensors.dtypes import (
            is_real_scalar,
        )

        if not all(map(is_real_scalar, np.asarray(value, dtype=object).flat)):
            raise ValueError(f"Expected real numeric {key}.")
        tensor = torch.as_tensor(value, dtype=torch.float64, device=device)
    if (
        not width
        or tensor.numel() % width
        or (tensor.ndim > 1 and tensor.shape[-1] != width)
    ):
        raise ValueError(
            f"{key} needs {width} values per entry, got shape {tuple(tensor.shape)}"
        )
    return tensor.reshape(-1, width)


def _type_table(
    names: tuple[str, ...], mapping: dict[int, int] | None, device: torch.device
) -> torch.Tensor:
    if mapping is None:
        unknown = [n for n in names if n not in PERIODIC_TABLE]
        if unknown:
            raise ValueError(
                f"Supply atomic_number_to_type for non-element types {unknown}."
            )
        mapping = {atomic_number(n): i for i, n in enumerate(names)}
    # Both ends are invalid so that clamping never turns an unknown
    # atomic number into the highest-numbered valid element.
    table = np.full(len(PERIODIC_TABLE) + 2, -1, dtype=np.int64)
    for z, index in mapping.items():
        if (
            not isinstance(z, Integral)
            or isinstance(z, bool)
            or not 1 <= z <= len(PERIODIC_TABLE)
        ):
            raise ValueError(
                f"Expected an integer atomic number in [1, {len(PERIODIC_TABLE)}], got {z!r}."
            )
        table[z] = check_type_index(index, len(names))
    return torch.as_tensor(table, dtype=torch.int64, device=device)


class DeePMDModelWrapper(nn.Module, BaseModelMixin):
    """Evaluate full MATRIX neighbor lists on the session device.

    Parameters
    ----------
    model : str, Path, torch.nn.Module or Session
        Checkpoint, deployed program, selected model or borrowed session.
    task : str, optional
        Checkpoint task. Required for freezing named tasks.
    device : str or torch.device, optional
        Device for the model and all borrowed batch tensors.
    freeze : bool, optional
        Publish a candidate program, compressing eligible terms.
    domain : DomainConfig, optional
        Spatial decomposition of one system. For collective freezing, supply
        the same mesh on every rank. Only the mesh leader publishes the file.
    destination : str or Path, optional
        Program path. Required when freezing a live module.
    dynamic_charge_spin : bool, optional
        Require a program supporting changes of charge and multiplicity.
    compute_stress : bool, optional
        Include tensile-positive stress in eV/Å³.
    neighbor_skin : float, optional
        Extra candidate distance in Å.
    atomic_number_to_type : dict, optional
        Map atomic numbers to zero-based model indices.
    default_charge_spin : sequence, optional
        Missing total charge and multiplicity, independent of atomic moments.
    default_fparam, default_aparam : array_like, optional
        Shared parameters or one row per system and atom, respectively.
    fparam_key, aparam_key, magnetic_moments_key : str, optional
        Batch keys for frame parameters, atom parameters and Cartesian
        magnetic moments in μB.
    """

    def __init__(
        self,
        model: str | Path | nn.Module | infer.Session,
        *,
        device: str | torch.device | None = None,
        task: str | None = None,
        freeze: bool = False,
        domain: DomainConfig | None = None,
        destination: str | Path | None = None,
        dynamic_charge_spin: bool = False,
        compute_stress: bool = False,
        neighbor_skin: float = 0.0,
        atomic_number_to_type: dict[int, int] | None = None,
        default_charge_spin: Sequence[float] | None = None,
        default_fparam: Sequence[float] | torch.Tensor | None = None,
        default_aparam: Sequence[float] | torch.Tensor | None = None,
        fparam_key: str = "fparam",
        aparam_key: str = "aparam",
        magnetic_moments_key: str = "magnetic_moments",
    ) -> None:
        super().__init__()
        if (destination is not None or dynamic_charge_spin) and not freeze:
            raise ValueError("Deployment options require freeze=True.")
        self.domain = domain
        self.fparam_key = fparam_key
        self.aparam_key = aparam_key
        self.magnetic_moments_key = magnetic_moments_key
        self.artifact: Artifact | None = None
        with ExitStack() as owned:

            def bind(session: infer.Session) -> None:
                self.session = session
                self._configure(
                    compute_stress,
                    neighbor_skin,
                    atomic_number_to_type,
                    default_charge_spin,
                    default_fparam,
                    default_aparam,
                )

            if isinstance(model, infer.Session):
                if task is not None or device is not None or freeze:
                    raise ValueError("A borrowed session retains its task and device.")
                bind(model)
            elif freeze:

                def accept(staged: Artifact) -> None:
                    session = infer.open_session(
                        staged.path, expected=staged.identity, device=device
                    )
                    bind(owned.enter_context(session))
                    session.prepare(outputs=self._outputs, target=self._target)

                if domain is None:
                    self.artifact = freeze_potential(
                        model,
                        destination,
                        task=task,
                        host="nvalchemi",
                        candidates=True,
                        device=device,
                        accept=accept,
                        dynamic_charge_spin=dynamic_charge_spin,
                    )
                else:
                    from .collective_freeze import (
                        freeze_domain,
                    )

                    self.artifact = freeze_domain(
                        self,
                        model,
                        destination,
                        task=task,
                        device=device,
                        accept=accept,
                        dynamic_charge_spin=dynamic_charge_spin,
                    )
            else:
                session = infer.open_session(model, task=task, device=device)
                bind(owned.enter_context(session))
            self._resources = owned.pop_all()
        self.eval()

    def _configure(
        self,
        stress: bool,
        skin: float,
        mapping: dict[int, int] | None,
        state: Sequence[float] | None,
        fparam: Sequence[float] | torch.Tensor | None,
        aparam: Sequence[float] | torch.Tensor | None,
    ) -> None:
        if not np.isfinite(skin) or skin < 0:
            raise ValueError("neighbor_skin must be finite and non-negative")
        session = self.session
        if session.has_virtual_sites:
            raise NotImplementedError(
                "Use an ASE or LAMMPS search for displaced virtual sites."
            )
        if session.bounded_neighbors:
            raise NotImplementedError(
                "NVALCHEMI needs full neighborhoods. Use ASE or LAMMPS for bounded models."
            )
        layout = "domain" if self.domain is not None else "candidates"
        self._target = execution.Target(session.device, layout)
        self.rcut = session.cutoff
        if (
            self.domain is not None
            and self.domain.effective_ghost_width() < self.rcut + skin
        ):
            raise ValueError(
                f"DeePMD requires a halo at least {self.rcut + skin} Å wide."
            )
        self._outputs = tuple(
            name
            for name, spec in POTENTIAL_OUTPUTS.items()
            if session.output_specs.get(name) == spec
        )
        if "energy" not in self._outputs or "force" not in self._outputs:
            raise ValueError(
                "The selected task must provide energies and spatial forces."
            )
        if stress and "virial" not in self._outputs:
            raise ValueError("Requested stress requires a virial in eV.")
        self.register_buffer(
            "_lut",
            _type_table(session.type_map, mapping, session.device),
            persistent=False,
        )
        defaults = session.default_values
        self._defaults = {}
        for name, value in (
            ("fparam", fparam),
            ("aparam", aparam),
            ("charge_spin", None if state is None else validate_charge_state(state)),
        ):
            if value is None and not session.borrowed:
                value = defaults.get(name)
            if value is not None:
                if name not in session.input_specs:
                    raise ValueError(f"This model has no {name} input.")
                width = session.input_specs[name].axes[-1]
                self._defaults[name] = _parameter_rows(
                    value, name, width, session.device
                )

        outputs = {name for name, key in OUTPUT_FIELDS.items() if key in self._outputs}
        active = outputs.copy()
        if not stress:
            active.discard("stress")
        required = (
            {self.magnetic_moments_key} if "spin" in session.input_specs else set()
        )
        optional = {"cell", "pbc", "neighbor_matrix_shifts"}
        for name, keys in (
            ("fparam", (self.fparam_key,)),
            ("aparam", (self.aparam_key,)),
            ("charge_spin", ("charge", "spin")),
        ):
            if name in session.input_specs:
                (
                    optional if name in self._defaults or name in defaults else required
                ).update(keys)
        self.model_config = ModelConfig(
            outputs=frozenset(outputs),
            active_outputs=active,
            autograd_outputs=frozenset(),
            required_inputs=frozenset(required),
            optional_inputs=frozenset(optional),
            supports_pbc=True,
            neighbor_config=NeighborConfig(
                cutoff=self.rcut,
                format=NeighborListFormat.MATRIX,
                half_list=False,
                skin=skin,
            ),
        )

    @property
    def device(self) -> torch.device:
        return self.session.device

    def make_neighbor_hooks(
        self, max_neighbors: int | None = None, neighbor_list_method: str | None = None
    ) -> list[NeighborListHook]:
        """Maintain neighbor rows across atom migrations."""
        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
        ):
            return super().make_neighbor_hooks(max_neighbors, neighbor_list_method)
        from nvalchemi.dynamics import (
            DynamicsStage,
        )

        from .halo import (
            DomainNeighbors,
        )

        config = self.model_config.neighbor_config
        return [
            DomainNeighbors(
                config,
                stage=DynamicsStage.BEFORE_COMPUTE,
                skin=config.skin,
                max_neighbors=max_neighbors,
                method=neighbor_list_method,
            )
        ]

    def distribution_spec(self, strategy: StrategyKind | None = None) -> MLIPSpec:
        """Use spatial halos for one distributed system."""
        from .halo import (
            distribution_spec,
        )

        return distribution_spec(self, strategy)

    def distributed_setup(self, ctx: DistributedContext) -> None:
        """Bind the current halo and validate the required search radius."""
        from . import (
            domain,
        )

        domain.setup(self, ctx)

    def direct_derivative_keys(self) -> set[str]:
        return {"forces", "stress", "magnetic_forces"} & self.model_config.outputs

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        if fn(self._lut).device != self.device:
            raise ValueError("Open the prediction session on the requested device.")
        return self

    def close(self) -> None:
        """Release the session if owned by this wrapper."""
        self._resources.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def _default(self, name: str) -> torch.Tensor | None:
        value = self._defaults.get(name)
        if value is None and self.session.borrowed:
            current = self.session.default_values.get(name)
            if current is not None:
                return torch.tensor([current], device=self.device, dtype=torch.float64)
        return value

    def _charge_spin(self, data: AtomicData | Batch, n: int) -> torch.Tensor | None:
        columns = (getattr(data, "charge", None), getattr(data, "spin", None))
        if "charge_spin" not in self.session.input_specs:
            if any(value is not None for value in columns):
                raise ValueError("This model has no charge/spin conditioning.")
            return None
        default = (
            self._default("charge_spin") if any(c is None for c in columns) else None
        )
        if default is not None and all(value is None for value in columns):
            return default.expand(n, -1)
        values = []
        for index, field in enumerate(columns):
            if field is None:
                if default is None:
                    raise ValueError(
                        "Both charge and spin are required without a default."
                    )
                column = default[:, index].expand(n)
            else:
                if field.dtype == torch.bool or field.is_complex():
                    raise ValueError("Charge and multiplicity must be real integers.")
                column = _prefix(field, n)
                if column.numel() != n or column.device != self.device:
                    raise ValueError(
                        "charge and spin require one value per graph on the model device"
                    )
                column = column.reshape(n)
            values.append(column)
        return torch.stack(values, dim=1)

    def _parameters_for(
        self,
        data: AtomicData | Batch,
        name: str,
        key: str,
        length: int,
        capacity: int,
    ) -> torch.Tensor | None:
        value = getattr(data, key, None)
        spec = self.session.input_specs.get(name)
        if spec is None:
            if value is not None:
                raise ValueError(f"The selected task does not accept {key}.")
            return None
        width = spec.axes[-1]
        if value is None:
            rows = self._default(name)
            if rows is None:
                raise ValueError(f"{key} is required by this model")
        else:
            if value.device != self.device:
                raise ValueError(f"Expected {key} on {self.device}, got {value.device}")
            # Only tensors with a row axis can contain reserved capacity.
            if (value.ndim > 1 or (value.ndim == 1 and width == 1)) and value.shape[
                0
            ] == capacity:
                value = _prefix(value, length)
            rows = _parameter_rows(value, key, width, self.device)
        if rows.shape[0] not in (1, length):
            raise ValueError(
                f"{key} needs {width} values per entry for {length} entries"
            )
        return rows.expand(length, width)

    @property
    def _condition_levels(self) -> tuple[tuple[str, str], ...]:
        """Batch keys and their required storage levels."""
        return (
            (self.fparam_key, "system"),
            (self.aparam_key, "atoms"),
            (self.magnetic_moments_key, "atoms"),
            ("charge", "system"),
            ("spin", "system"),
        )

    def batch_views(
        self,
        data: AtomicData | Batch,
        *,
        collective: bool = False,
        active: set[str] | None = None,
    ) -> BatchViews:
        """Borrow live host rows. Domain calls check values collectively."""
        if active is None:
            active = self.output_data()
        if isinstance(data, AtomicData):
            n = len(data.positions)
            nf = capacity = 1
            batch_idx = data.atomic_numbers.new_zeros(n)
            ptr = data.atomic_numbers.new_tensor([0, n])
        else:
            batch_idx = data.batch_idx
            n = len(batch_idx)
            nf = data.num_graphs
            capacity = data.system_capacity
            for level, fields in data.level_keys.items():
                for key, expected in self._condition_levels:
                    if key in fields and level != expected:
                        raise ValueError(
                            f"Expected {key} on {expected} rows, got {level}"
                        )
            ptr = _prefix(data.batch_ptr, nf + 1)
        device = self.device
        positions = _prefix(data.positions, n)
        numbers = _prefix(data.atomic_numbers, n)
        check_view("batch_idx", batch_idx, (n,), _INDEX_DTYPES, device)
        check_view("batch_ptr", ptr, (nf + 1,), _INDEX_DTYPES, device)
        check_view("positions", positions, (n, 3), _POSITION_DTYPES, device)
        check_view("atomic_numbers", numbers, (n,), _INDEX_DTYPES, device)
        matrix = _field(data, "neighbor_matrix", n)
        counts = _field(data, "num_neighbors", n)
        if matrix is None or counts is None or matrix.ndim != 2:
            raise ValueError(
                "Use nvalchemi.neighbors.compute_neighbors to supply a full MATRIX list."
            )
        check_view(
            "neighbor_matrix", matrix, (n, matrix.shape[1]), _INDEX_DTYPES, device
        )
        check_view("num_neighbors", counts, (n,), _INDEX_DTYPES, device)
        cell = _field(data, "cell", nf)
        pbc = _field(data, "pbc", nf)
        if cell is not None:
            check_view("cell", cell, (nf, 3, 3), _POSITION_DTYPES, device)
        if pbc is not None:
            check_view("pbc", pbc, (nf, 3), (torch.bool,), device)
        shifts = _field(data, "neighbor_matrix_shifts", n)
        # An open search can leave stale shifts from a periodic step.
        if shifts is not None and shifts.shape != (*matrix.shape, 3):
            shifts = None
        if shifts is not None:
            check_view(
                "neighbor_matrix_shifts",
                shifts,
                (*matrix.shape, 3),
                _INDEX_DTYPES,
                device,
            )
        if "stress" in active and cell is None and not collective and nf:
            raise ValueError("Stress requires an explicit cell.")

        moments = None
        if "spin" in self.session.input_specs:
            moments = _field(data, self.magnetic_moments_key, n)
            if moments is None:
                raise ValueError(f"Provide Cartesian {self.magnetic_moments_key} in μB")
            check_view(
                self.magnetic_moments_key, moments, (n, 3), _POSITION_DTYPES, device
            )
        fparam = aparam = None
        if active and nf:
            fparam = self._parameters_for(data, "fparam", self.fparam_key, nf, capacity)
            aparam = self._parameters_for(
                data, "aparam", self.aparam_key, n, len(data.positions)
            )
        # External writes need not advance PyTorch versions. Map species and
        # electronic states from the current device rows on every submission.
        return BatchViews(
            positions=positions,
            types=self._lut[numbers.clamp(0, len(self._lut) - 1)],
            batch_idx=batch_idx,
            ptr=ptr,
            matrix=matrix,
            counts=counts,
            shifts=shifts,
            cell=cell,
            pbc=pbc,
            charge_spin=self._charge_spin(data, nf) if nf else None,
            fparam=fparam,
            aparam=aparam,
            moments=moments,
            active_outputs=tuple(name for name in OUTPUT_FIELDS if name in active),
        )

    @torch.no_grad()
    def host_outputs(
        self,
        batch: BatchViews,
        result: ModelOutputs,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return values in host order and device checks for required rows."""
        dtype = batch.positions.dtype
        output = {}
        checks = {}
        for key in batch.active_outputs:
            name = OUTPUT_FIELDS[key]
            value = result[name]
            valid = (
                result.valid(name)
                if name == "force_mag"
                else result.validity_mask(name)
            )
            if name in ("force", "force_mag") and value.ndim == 3:
                value = batch.live(value)
                if valid is not None:
                    valid = batch.live(valid)
            if name == "force_mag":
                if key == "magnetic_mask":
                    output[key] = valid
                    continue
                value = torch.where(valid[:, None], value, 0)
            elif valid is not None:
                checks[name] = valid.all()
            if name == "energy":
                value = value.reshape(batch.frames, 1)
            elif name == "virial":
                volume = cell_volume(batch.cell.double()).reshape(-1)
                if batch.pbc is not None:
                    periodic = batch.pbc.any(1)
                    volume = torch.where(periodic, volume, 1.0)
                    value = torch.where(periodic[:, None, None], value, 0.0)
                value = stress_from_virial(symmetric_part(value), volume)
            output[key] = value.to(dtype)
            checks[f"finite {name}"] = torch.isfinite(output[key]).all()
        return output, checks

    def _empty(self, batch: BatchViews) -> dict[str, torch.Tensor]:
        shapes = {
            "forces": (0, 3),
            "magnetic_forces": (0, 3),
            "magnetic_mask": (0,),
            "energy": (batch.frames, 1),
            "stress": (batch.frames, 3, 3),
        }
        return {
            name: batch.positions.new_zeros(
                shapes[name],
                dtype=torch.bool if name == "magnetic_mask" else batch.positions.dtype,
            )
            for name in batch.active_outputs
        }

    @torch.inference_mode(False)
    def forward(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Evaluate occupied MATRIX rows without rebuilding neighbors."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from . import (
                domain,
            )

            if (ctx := domain.current(self)) is not None:
                return domain.evaluate(self, ctx, data)
        active = self.output_data()
        if not active:
            return {}
        batch = self.batch_views(data, active=active)
        if not batch.frames:
            return self._empty(batch)
        evaluate = self.session.prepare(outputs=batch.outputs, target=self._target)
        parts = []
        for group, periodic in batch.groups(
            partial_pbc=self.session.supports_partial_pbc
        ):
            frames, inputs = group.inputs(evaluate.geometry_dtypes(periodic))
            result = evaluate(frames, **inputs)
            values, checks = self.host_outputs(group, result)
            if checks:
                complete = torch.stack(tuple(checks.values())).tolist()
                for name, ok in zip(checks, complete, strict=True):
                    if not ok:
                        raise ValueError(
                            f"The model does not define {name} for all live rows."
                        )
            parts.append(values)
        if len(parts) == 1:
            return parts[0]
        return {
            key: torch.cat([part[key] for part in parts])
            for key in batch.active_outputs
        }

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        spec = self.session.feature_specs.get("descriptor")
        if spec is None or "spin" in self.session.input_specs:
            raise ValueError(
                "Descriptor embeddings require a nonmagnetic source model."
            )
        return {
            "node_embeddings": (spec.axes[-1],),
            "graph_embeddings": (spec.axes[-1],),
        }

    def _check_embedding_targets(self, data: AtomicData | Batch) -> None:
        """Reject input keys and shared storage before modifying the batch schema."""
        inputs = {
            "positions",
            "atomic_numbers",
            "batch_idx",
            "batch_ptr",
            "neighbor_matrix",
            "neighbor_matrix_shifts",
            "num_neighbors",
            "cell",
            "pbc",
            "charge",
            "spin",
        }
        for name, key in (("fparam", self.fparam_key), ("aparam", self.aparam_key)):
            if name in self.session.input_specs:
                inputs.add(key)
        for name in self.embedding_shapes:
            target = getattr(data, name, None)
            if name in inputs:
                raise ValueError(f"Cannot use input {name} as an embedding target.")
            if target is None or not target.numel():
                continue
            for key in inputs:
                value = getattr(data, key, None)
                if (
                    value is not None
                    and value.untyped_storage() == target.untyped_storage()
                ):
                    raise ValueError(
                        f"Embedding target {name} shares storage with {key}."
                    )
            inputs.add(name)

    @torch.inference_mode(False)
    def compute_embeddings(
        self, data: AtomicData | Batch, **kwargs: Any
    ) -> AtomicData | Batch:
        """Write live descriptors and their sums to the batch in model precision."""
        width = self.embedding_shapes["node_embeddings"][0]
        self._check_embedding_targets(data)
        batch = self.batch_views(data, active=set())
        nodes = batch.positions.new_empty(
            (0, width), dtype=self.session.descriptor_dtype
        )
        if batch.frames:
            evaluate = self.session.prepare(
                features=("descriptor",), target=self._target
            )
            parts = []
            for group, periodic in batch.groups(partial_pbc=True):
                frames, inputs = group.inputs(evaluate.geometry_dtypes(periodic))
                result = evaluate(frames, **inputs)
                mask = group.live(result.valid("descriptor"))
                parts.append(
                    torch.where(mask[:, None], group.live(result["descriptor"]), 0)
                )
            if parts:
                nodes = torch.cat(parts) if len(parts) > 1 else parts[0]
        sums = nodes.new_zeros((batch.frames, width)).index_add_(
            0, batch.batch_idx.long(), nodes
        )
        if isinstance(data, AtomicData):
            data.node_embeddings = nodes
            data.graph_embeddings = sums
            return data

        # Batch.add_key concatenates live rows, but transport buffers require
        # each field to span the entire capacity of its storage level.
        if "node_embeddings" not in data or "graph_embeddings" not in data:
            schema = data.get_level_schema()
            schema.set("node_embeddings", "atoms", dtype=nodes.dtype)
            schema.set("graph_embeddings", "system", dtype=sums.dtype)
            data.extend_level_schema(schema)
            if data.keys is not None:
                data.keys["node"].add("node_embeddings")
                data.keys["system"].add("graph_embeddings")

        for name, value, capacity in (
            ("node_embeddings", nodes, data.positions.shape[0]),
            ("graph_embeddings", sums, data.system_capacity),
        ):
            if capacity <= len(value):
                data[name] = value
                continue
            target = getattr(data, name, None)
            shape = (capacity, *value.shape[1:])
            if target is None or target.shape != shape or target.dtype != value.dtype:
                data[name] = value.new_empty(shape)
            data[name][: len(value)].copy_(value)
        return data
