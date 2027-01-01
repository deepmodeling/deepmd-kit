# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and feature extraction with exportable PyTorch models."""

from __future__ import (
    annotations,
)

import math
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import numpy as np

from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.geometry import (
    grid_input_coordinates,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.charge_state import (
    validate_charge_states,
)
from deepmd.dpmodel.nn.type_embed import (
    TypeEmbedNet,
)
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
)
from deepmd.execution.bindings.records import (
    charge_state_owner,
    restore_feature_model,
    serialize_model,
)
from deepmd.execution.programs.archive import (
    decode_model_record,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.execution.runtime.policy import (
    validation_policy,
)
from deepmd.execution.runtime.precision import (
    host_matmul_precision,
)
from deepmd.execution.runtime.submission import (
    GraphSubmission,
)
from deepmd.execution.runtime.target import (
    cuda_device,
    kernel_target,
)
from deepmd.infer.graph.evaluator import (
    GraphEvaluator,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    LiveGraph,
)
from deepmd.infer.session.base import (
    ModelEvaluator,
)
from deepmd.infer.session.loader import (
    ModelBinding,
    load_model,
)
from deepmd.inspection import (
    count_parameters,
    observed_types,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import ase.neighborlist

    from deepmd.dpmodel.atomic_model.base_atomic_model import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.options import (
        CheckpointHead,
    )


def _element_tables(atomic: BaseAtomicModel) -> Iterator[torch.Tensor]:
    """Yield descriptor tables in the element order of the enclosing model."""
    if isinstance(atomic, LinearEnergyAtomicModel):
        for child, mapping in zip(atomic.models, atomic.mapping_list, strict=True):
            for table in _element_tables(child):
                # The last row is padding, independent of the child's element set.
                yield torch.cat((table.index_select(0, mapping), table[-1:]))
    elif isinstance(atomic, DPAtomicModel):
        for leaf in atomic.descriptor.iter_leaf_descriptors():
            embedding = getattr(leaf, "type_embedding", None)
            if isinstance(embedding, TypeEmbedNet):
                yield embedding()


class InferenceSession(ModelEvaluator):
    """Evaluate live PyTorch models and exported programs on neighbor graphs.

    Parameters
    ----------
    model_file : str or torch.nn.Module or dict
        The name of a .pt, .pte or .pt2 model file, a live module or its
        serialized model record.
    head : str or 0, optional
        Select a task as described in :class:`deepmd.infer.DeepEval`.
    device : str or torch.device, optional
        Execution device. A compiled package fixes its device type.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        See :class:`deepmd.infer.DeepEval` for the atom budget. Automatic
        growth depends on the selected device.
    neighbor_list, nlist_backend, neighbor_graph_method, neighbor_skin
        Search options for PyTorch models as in :class:`deepmd.infer.DeepEval`.
    """

    _graph: GraphEvaluator | None = None

    @torch.inference_mode(False)
    def __init__(
        self,
        model_file: str | torch.nn.Module | dict,
        *,
        head: CheckpointHead = None,
        device: str | torch.device | None = None,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
    ) -> None:
        self._bind_model(
            load_model(model_file, head, device),
            model_file if isinstance(model_file, str) else None,
            auto_batch_size,
            neighbor_list,
            nlist_backend,
            neighbor_graph_method,
            neighbor_skin,
        )

    @classmethod
    @torch.inference_mode(False)
    def _from_binding(
        cls, binding: ModelBinding, model_path: str | None = None, **kwargs: Any
    ) -> Self:
        session = cls.__new__(cls)
        session._bind_model(binding, model_path, **kwargs)
        return session

    def _bind_model(
        self,
        binding: ModelBinding,
        model_path: str | None,
        auto_batch_size: bool | int | AutoBatchSize = True,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None = None,
        nlist_backend: str = "auto",
        neighbor_graph_method: str = "auto",
        neighbor_skin: float = 0.0,
    ) -> None:
        self.model_path = model_path
        self.device = binding.device
        # AOTInductor fixes operator choices at compile time. Neighbor
        # searches use the input device and still require its CUDA guard.
        self.fixed_device_type = isinstance(binding.runner, BoxedGraph)
        self._execution_scope = cuda_device if self.fixed_device_type else kernel_target
        self.metadata = binding.metadata
        self.output_def = binding.output_def
        self._model_def_script = binding.script
        self._selected_params = binding.params
        self._model_json = binding.model_json
        self._model = (
            binding.runner.model if isinstance(binding.runner, LiveGraph) else None
        )
        self.eager = self._model is not None
        self._supports_embedding = self.metadata.get("supports_embedding", False)
        hessian = (
            self._model is not None
            and self.output_kind == "ener"
            and self._model.do_grad_r("energy")
        )
        self._bind_interface(binding.params, neighbor_list, hessian=hessian)

        self.charge_state_fold = binding.charge_state_fold
        self._feature_charge_state: tuple[float, ...] | None = None

        self.auto_batch_size = AutoBatchSize.from_option(
            auto_batch_size, device=self.device
        )
        with cuda_device(self.device):
            self._graph = GraphEvaluator(
                binding.runner,
                self.metadata,
                self.device,
                output_def=self.output_def,
                outputs=self.graph_outputs,
                ntypes=self.get_ntypes(),
                neighbor_list=neighbor_list,
                nlist_backend=nlist_backend,
                neighbor_graph_method=neighbor_graph_method,
                neighbor_skin=neighbor_skin,
            )

    @property
    def graph(self) -> GraphEvaluator:
        """Return the executable graph while this session owns its resources."""
        if self._graph is None:
            raise RuntimeError("The inference session is closed.")
        return self._graph

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Retire replay buffers before releasing programs, weights and tables."""
        # Even an independent prediction owns compiled modules. Unloading
        # them during another session's capture invalidates that capture.
        if self._graph is None or GraphSubmission.defer_release(self.close):
            return
        with cuda_device(self.device):
            self._graph.close()
        self._graph = None
        self.charge_state_fold = None
        self._model = None
        self._model_json = b""

    def eager_record(self) -> dict[str, Any]:
        """Snapshot a live head for export or reconstruction on another device."""
        if not self.eager:
            raise ValueError("A live model or training checkpoint is required.")
        with kernel_target(self.device):
            record = serialize_model(
                self._weights("export"), deepcopy(self._selected_params)
            )
        # A deployment limit can change a descriptor's neighborhood without
        # changing the source network's feature interface.
        record["supports_embedding"] = self._supports_embedding
        return record

    def feature_model(self, feature: str) -> torch.nn.Module:
        """Expose the live or reconstructed network to a feature consumer."""
        if self.eager:
            return self.get_model()
        model = self._weights(feature)
        self._model_exposed = True
        return model

    def _weights(self, feature: str) -> torch.nn.Module:
        """Read session-owned weights, restoring an archive only on first use."""
        if self._model is not None:
            self.current_metadata()
            return self._model
        if self._graph is None:
            raise RuntimeError("The inference session is closed.")
        if not self._model_json:
            raise NotImplementedError(
                f"{feature} requires the original model weights. "
                "Load a .pt checkpoint or a .pt2 or .pte archive that "
                "includes the model record."
            )
        record = decode_model_record(self._model_json, self.metadata)
        with (
            torch.inference_mode(False),
            kernel_target(self.device),
            validation_policy(None),
        ):
            model, self._supports_embedding = restore_feature_model(record)
            self._model = model.to(self.device).eval()
        return self._model

    def active_charge_state(self, *, feature: bool) -> tuple[float, ...] | None:
        """Return the condition of the tables used by the requested operation."""
        if feature:
            return self._feature_charge_state
        fold = self.charge_state_fold
        return fold.current if fold is not None else None

    def prepare_charge_spin(
        self,
        nframes: int,
        charge_spin: np.ndarray | None,
        *,
        feature_model: torch.nn.Module | None = None,
    ) -> np.ndarray | None:
        """Bind a shared folded condition or resolve one state per frame.

        The compiled program and the deserialized descriptor own independent
        tables. Only an explicit forward input has a frame axis to split.
        """
        fold = self.charge_state_fold
        if fold is not None:
            state = fold.resolve(charge_spin, nframes)
            current = self.active_charge_state(feature=feature_model is not None)
            if state != current:
                # The rebuilt tables persist beyond this forward and must use
                # the same host precision as the compiled program.
                with cuda_device(self.device), host_matmul_precision():
                    if feature_model is not None:
                        owner = charge_state_owner(feature_model.atomic_model)
                        if owner is None:
                            raise ValueError(
                                "The feature model has no unique folded charge state."
                            )
                        owner.descriptor.apply_charge_state(state)
                        self._feature_charge_state = state
                    else:
                        # A captured forward holds pointers to the folded constants.
                        self.graph.invalidate()
                        fold.apply(state)
            return None

        width = self.get_dim_chg_spin()
        if charge_spin is not None:
            if width:
                return validate_charge_states(charge_spin, nframes=nframes, width=width)
            if not self.has_chg_spin_ebd():
                raise ValueError("This model carries no charge/spin conditioning.")
            raise ValueError(
                "This model's charge state is folded into its compressed tables. "
                "Freeze a .pt2 archive with a table rebuild to change the state."
            )
        if not width:
            if self.has_chg_spin_ebd() and not self.has_default_chg_spin():
                raise ValueError(
                    "Compressed components do not share a common `default_chg_spin`."
                )
            return None
        if self._default_charge_spin is None:
            raise ValueError(
                "charge_spin is required for this model but was not provided, "
                "and no default_chg_spin is stored in the model."
            )
        if nframes == 1:
            return self._default_charge_spin
        return np.broadcast_to(self._default_charge_spin, (nframes, width))

    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        keys: tuple[str, ...],
        *,
        charge_spin: np.ndarray | None,
        spin: np.ndarray | None,
        grid: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Restore the output axes of one batch before frame concatenation."""
        coords, cells, grid = grid_input_coordinates(coords, cells, grid, aparam)
        # Live derivatives require ordinary tensors from input construction
        # onward. The graph request controls gradient recording.
        with torch.inference_mode(not self.eager), self._execution_scope(self.device):
            result = self.graph.evaluate(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                keys,
                charge_spin=charge_spin,
                spins=spin,
                grid=grid,
                batch_size=self.auto_batch_size,
            )
            return self._collect_outputs(
                result,
                keys,
                *coords.shape[:2],
                ngrid=grid.shape[1] if grid is not None else 0,
            )

    def _collect_outputs(
        self,
        result: dict,
        keys: tuple[str, ...],
        nframes: int,
        natoms: int,
        *,
        ngrid: int = 0,
    ) -> dict[str, np.ndarray]:
        """Restore public axes once, before concatenating independent batches."""
        outputs = {}
        for key in keys:
            value = result.get(key)
            field = self.graph_outputs[key]
            if value is None:
                raise RuntimeError(
                    f"The model did not return the requested output {key!r}."
                )
            shape = field.inference_shape(nframes, natoms, ngrid)
            if self.output_kind == "polar" and len(field.shape) == 2:
                shape[-2:] = [field.size]
            if isinstance(value, torch.Tensor):
                value = value.numpy(force=True)
            array = value.reshape(shape)
            if (
                field.category
                in (
                    OutputVariableCategory.DERV_R,
                    OutputVariableCategory.DERV_C,
                )
                and len(field.shape) > 1
            ):
                # Tensor derivatives expose components before the atom axis.
                array = np.moveaxis(array, 1, -2).reshape(
                    nframes, math.prod(field.shape[:-1]), natoms, field.shape[-1]
                )
            outputs[key] = array
        return outputs

    def get_model_def_script(self) -> dict:
        """Return an independent copy of the saved model definition."""
        return deepcopy(self._model_def_script)

    def get_model_size(self) -> dict[str, int]:
        """Count unique parameters in the selected branch, excluding buffers."""
        return count_parameters(self._weights("get_model_size"))

    def get_observed_types(self) -> dict:
        """Read selected-branch metadata, consulting the bias mask if absent."""
        result = observed_types(
            self._selected_params, lambda: self._weights("get_observed_types")
        )
        return {
            "type_num": result["type_num"],
            "observed_type": list(result["observed_type"]),
        }

    def serialize(self) -> dict[str, Any]:
        """Return the checkpoint or archived weights independently of the active state."""
        if self._model_json:
            return decode_model_record(self._model_json)["model"]
        return self._weights("serialize").serialize()

    def get_model(self) -> Any:
        """Return the live model or the loaded deployment program."""
        runner = self.graph.runner
        if isinstance(runner, LiveGraph):
            self._model_exposed = True
            return runner.share_model()
        return runner

    @torch.no_grad()
    def eval_typeebd(self) -> np.ndarray:
        """Return exposed species tables in model order, excluding frame conditions.

        Returns
        -------
        np.ndarray
            Features with shape (nrows, embedding_width), including virtual
            backbone types and a final padding row when present.

        Raises
        ------
        KeyError
            If no descriptor exposes a species table through this interface.
        NotImplementedError
            If the archive was loaded in metadata-only mode.
        """
        model = self._weights("eval_typeebd")
        with kernel_target(self.device), self.graph.precision.applied(training=False):
            tables = list(_element_tables(model.atomic_model))
        if not tables:
            raise KeyError(
                "No descriptor in this model exposes a species table through eval_typeebd()."
            )
        return torch.cat(tables, dim=1).cpu().numpy()

    def eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        charge_spin: np.ndarray | None = None,
        dtype: str = "fp32",
        *,
        output: str = "all",
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Evaluate one feature or the full set in a single graph pass per batch."""
        if output not in ("all", "descriptor", "atomic_feature"):
            raise ValueError(
                f"Expected 'all', 'descriptor' or 'atomic_feature', got {output!r}."
            )
        if dtype not in ("fp32", "fp64", "native"):
            raise ValueError("dtype must be one of 'fp32', 'fp64', or 'native'.")
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords,
            cells,
            atom_types,
            fparam,
            aparam,
            descriptor_only=output == "descriptor",
        )
        charge_spin = self.prepare_embedding(nf, charge_spin, output=output)
        return self._eval_func(self._eval_embedding, nf, na)(
            coords, cells, atom_types, fparam, aparam, charge_spin, dtype, output=output
        )

    def embedding_spec(self) -> tuple[int, torch.dtype]:
        """Return the node descriptor width and native dtype on this graph."""
        model = self._weights("compute_embeddings")
        return model.atomic_model.get_embedding_spec(torch, self.graph.edge_dtype)

    def prepare_embedding(
        self, nframes: int, charge_spin: np.ndarray | None, *, output: str = "all"
    ) -> np.ndarray | None:
        """Select the feature source independently of the prediction program."""
        if self.has_spin:
            raise NotImplementedError(
                "Feature extraction is not supported for spin models."
            )
        model = self._weights("eval_embedding")
        if output == "all" and not self._supports_embedding:
            raise NotImplementedError(
                "eval_embedding requires neighbor-graph access to both a learned "
                "descriptor and the input of a shared fitting output layer."
            )
        if not nframes:
            return None
        return self.prepare_charge_spin(nframes, charge_spin, feature_model=model)

    def embedding_graph(
        self,
        graph: NeighborGraph,
        atype: torch.Tensor,
        *,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: np.ndarray | torch.Tensor | None,
        output: str,
    ) -> dict[str, torch.Tensor]:
        """Evaluate features on compact nodes after :meth:`prepare_embedding`.

        The caller binds the kernel target while building the graph.
        Matrix inputs carry the validated frame conditions on the host.
        A session-built batch already has them in the descriptor precision.
        """
        with self.graph.precision.applied(training=False):
            if isinstance(charge_spin, np.ndarray):
                charge_spin = self.graph.inputs.charge_spin(charge_spin)
            return self._model.atomic_model.forward_common_embedding_graph(
                graph,
                atype,
                fparam=fparam,
                aparam=aparam,
                charge_spin=charge_spin,
                output=output,
            )

    @torch.no_grad()
    def _eval_embedding(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        dtype: str = "native",
        *,
        output: str = "all",
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Evaluate the requested features using the deployed neighbor selection."""
        nframes, natoms = coords.shape[:2]
        with kernel_target(self.device):
            batch, inputs = self.graph.inputs.prepare_batch(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                descriptor_only=output == "descriptor",
            )
            features = self.embedding_graph(
                batch.graph,
                inputs.atype,
                fparam=inputs.fparam,
                aparam=inputs.aparam,
                charge_spin=inputs.charge_spin,
                output=output,
            )
            if batch.node_index is not None:
                features = batch.restore(
                    features,
                    {},
                    natoms,
                    extra_nodes=("descriptor", "atomic_feature"),
                )

        def emit(name: str, *axes: int) -> np.ndarray:
            value = features[name]
            if dtype != "native":
                value = value.to(torch.float32 if dtype == "fp32" else torch.float64)
            return value.cpu().numpy().reshape(*axes, value.shape[-1])

        if output != "all":
            return emit(output, nframes, natoms)
        return (
            emit("descriptor", nframes, natoms),
            emit("atomic_feature", nframes, natoms),
            emit("structural_feature", nframes),
        )
