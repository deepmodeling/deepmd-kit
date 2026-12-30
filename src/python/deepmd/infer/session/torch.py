# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inference and feature extraction with exportable PyTorch models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.atomic_model.geometry import (
    grid_input_coordinates,
)
from deepmd.execution.bindings.records import (
    restore_feature_model,
    serialize_model,
)
from deepmd.execution.kernels.dispatch import (
    kernel_target,
)
from deepmd.execution.programs.archive import (
    decode_model_record,
)
from deepmd.execution.runtime.batch_size import (
    AutoBatchSize,
)
from deepmd.infer.graph.evaluator import (
    GraphEvaluator,
)
from deepmd.infer.graph.program import (
    LiveGraph,
)
from deepmd.infer.session.base import (
    ModelEvaluator,
)
from deepmd.infer.session.charge_state import (
    charge_states_per_frame,
    single_charge_state,
)
from deepmd.infer.session.inspection import (
    count_parameters,
    observed_types,
)
from deepmd.infer.session.loader import (
    load_model,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.config.branches import (
        CheckpointHead,
    )


class InferenceSession(ModelEvaluator):
    """Evaluate live PyTorch models and exported programs on neighbor graphs.

    Parameters
    ----------
    model_file : str or torch.nn.Module or dict
        The name of a .pt, .pte or .pt2 model file, a live module or its
        serialized model record.
    head : str or int, optional
        Selected task in a multi-task checkpoint.
    device : str or torch.device, optional
        Execution device. A compiled package fixes its device type.
    auto_batch_size : bool or int or AutoBatchSize, default: True
        If True, automatic batch size will be used. If int, it will be used
        as the initial batch size.
    neighbor_list : ase.neighborlist.NewPrimitiveNeighborList, optional
        The ASE neighbor list for a bounded neighborhood. If None, the
        neighbor list will be built natively. Explicit neighbor lists are
        rejected for models that need the complete cutoff neighborhood. Use
        ``neighbor_graph_method="ase"`` for ASE-based graph construction.
    nlist_backend : str, default: "auto"
        Bounded models accept ``"auto"``, ``"vesin"``, ``"nv"`` and ``"native"``.
        Grid and bounded spin models use the native search by default.
        For full neighborhoods leave ``nlist_backend="auto"`` and set
        ``neighbor_graph_method``.
    neighbor_graph_method : str, default: "auto"
        Search for all neighbors within the cutoff. The default selects an
        available search for the device and frame count. Explicit choices are
        ``"dense"``, ``"ase"``, ``"cell"``, ``"vesin"`` and ``"nv"``. The CPU-only
        ``"cell"`` search transfers the graph to the model device before inference.
    neighbor_skin : float, default: 0.0
        Neighbor-search skin in angstrom. Zero disables Verlet caching.
    **kwargs : dict
        Keyword arguments.
    """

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
        **kwargs: Any,
    ) -> None:
        binding = load_model(model_file, head, device)
        self.model_path = model_file if isinstance(model_file, str) else None
        self.device = binding.device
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
        self._supports_hessian = (
            self._model is not None
            and self.output_kind == "ener"
            and self._model.do_grad_r("energy")
        )
        self._bind_interface()

        self.charge_state_fold = binding.charge_state_fold
        self._feature_charge_state: tuple[float, ...] | None = None
        self._default_charge_spin: np.ndarray | None = None
        width = self.get_dim_chg_spin()
        if width and self.has_default_chg_spin():
            default = single_charge_state(self.metadata["default_chg_spin"], width)
            self._default_charge_spin = np.array([default], dtype=np.float64)

        self.auto_batch_size = AutoBatchSize.from_option(
            auto_batch_size, device=self.device
        )
        self._graph: GraphEvaluator | None = GraphEvaluator(
            binding.runner,
            self.metadata,
            self.device,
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

    def close(self) -> None:
        """Retire replay buffers before releasing programs, weights and tables."""
        if self._graph is not None:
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
            record = serialize_model(self.get_model(), self._selected_params)
        # A deployment limit can change a descriptor's neighborhood without
        # changing the source network's feature interface.
        record["supports_embedding"] = self._supports_embedding
        return record

    def feature_model(self, feature: str) -> torch.nn.Module:
        """Restore archived weights only when an operation needs the network."""
        if self._model is not None:
            return self._model
        if self._graph is None:
            raise RuntimeError("The inference session is closed.")
        if not self._model_json:
            raise NotImplementedError(
                f"{feature} requires the dpmodel instance. This metadata-only "
                "archive has no 'model.json'. Use a training checkpoint or a "
                "deployment archive containing the model weights."
            )
        record = decode_model_record(self._model_json, self.metadata)
        with torch.inference_mode(False), kernel_target(self.device):
            model, self._supports_embedding = restore_feature_model(record)
            self._model = model.to(self.device).eval()
        return self._model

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
            state = fold.resolve(charge_spin)
            if feature_model is not None:
                if state != self._feature_charge_state:
                    learned, _ = feature_model.atomic_model.fused_decomposition()
                    learned.descriptor.apply_charge_state(state)
                    self._feature_charge_state = state
            elif state != fold.current:
                # A captured forward holds pointers to the folded constants.
                self.graph.invalidate()
                fold.apply(state)
            return None

        width = self.get_dim_chg_spin()
        if charge_spin is not None:
            if width:
                return charge_states_per_frame(charge_spin, nframes, width)
            if not self.has_chg_spin_ebd():
                raise ValueError("This model carries no charge/spin conditioning.")
            raise ValueError(
                "This model's charge state is folded into its compressed tables. "
                "Freeze a .pt2 archive with a table rebuild to change the state."
            )
        if not width:
            return None
        if self._default_charge_spin is None:
            raise ValueError(
                "charge_spin is required for this model but was not provided, "
                "and no default_chg_spin is stored in the model."
            )
        if nframes == 1:
            return self._default_charge_spin
        return np.broadcast_to(self._default_charge_spin, (nframes, width))

    def get_supports_hessian(self) -> bool:
        """Only live energy models with coordinate gradients can differentiate forces."""
        return self._supports_hessian

    def _eval_model(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        keys: tuple[str, ...],
        *,
        charge_spin: np.ndarray | None = None,
        spin: np.ndarray | None = None,
        versions: tuple[object | None, object | None] = (None, None),
        grid: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Restore the output axes of one batch before frame concatenation."""
        coords, cells, grid = grid_input_coordinates(coords, cells, grid, aparam)
        # Live derivatives require ordinary tensors from input construction
        # onward. The graph request controls gradient recording.
        with torch.inference_mode(not self.eager):
            result = self.graph.evaluate(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                keys,
                charge_spin,
                spin,
                versions,
                grid,
                batch_size=self.auto_batch_size,
            )
            return self._collect_outputs(
                result,
                keys,
                *coords.shape[:2],
                ngrid=grid.shape[1] if grid is not None else 0,
            )

    @staticmethod
    def _output_array(value: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    def get_model_def_script(self) -> dict:
        """Get model definition script (training config)."""
        return self._model_def_script

    def get_model_size(self) -> dict[str, int]:
        """Count unique parameters in the selected branch, excluding buffers."""
        return count_parameters(self.feature_model("get_model_size"))

    def get_observed_types(self) -> dict:
        """Read selected-branch metadata, consulting the bias mask if absent."""
        return observed_types(
            self._selected_params, lambda: self.feature_model("get_observed_types")
        )

    def serialize(self) -> dict[str, Any]:
        """Return the checkpoint or archived weights independently of the active state."""
        if self._model_json:
            return decode_model_record(self._model_json)["model"]
        return self.feature_model("serialize").serialize()

    def get_model(self) -> Any:
        """Return the live model or the loaded deployment program."""
        runner = self.graph.runner
        return runner.model if isinstance(runner, LiveGraph) else runner

    @torch.no_grad()
    def eval_typeebd(self) -> np.ndarray:
        """Evaluate type embedding.

        Returns
        -------
        np.ndarray
            Type embedding array of shape ``(ntypes, tebd_dim)``.

        Raises
        ------
        KeyError
            If the model has no type embedding networks.
        NotImplementedError
            If the archive was loaded in metadata-only mode.
        """
        from deepmd.dpmodel.nn.type_embed import TypeEmbedNet as TypeEmbedNetDP
        from deepmd.execution.bindings.models import (
            SpinModel,
        )

        model = self.feature_model("eval_typeebd")
        if isinstance(model, SpinModel):
            # Virtual spin sites share the backbone's type embeddings.
            model = model.backbone_model
        out = []
        for mm in model.modules():
            if isinstance(mm, TypeEmbedNetDP):
                out.append(mm())
        if not out:
            raise KeyError("The model has no type embedding networks.")
        typeebd = torch.cat(out, dim=1)
        return typeebd.detach().cpu().numpy()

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
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Evaluate one feature or the full set in a single graph pass per batch."""
        if dtype not in ("fp32", "fp64", "native"):
            raise ValueError("dtype must be one of 'fp32', 'fp64', or 'native'.")
        coords, cells, atom_types, fparam, aparam, nf, na = self._batch_inputs(
            coords, cells, atom_types, fparam, aparam
        )
        charge_spin = self.prepare_embedding(nf, charge_spin, output=output)
        return self._eval_func(self._eval_embedding, nf, na)(
            coords, cells, atom_types, fparam, aparam, charge_spin, dtype, output=output
        )

    def prepare_embedding(
        self, nframes: int, charge_spin: np.ndarray | None, *, output: str = "all"
    ) -> np.ndarray | None:
        """Select the feature source independently of the prediction program."""
        if self.get_has_spin():
            raise NotImplementedError(
                "Feature extraction is not supported for spin models."
            )
        model = self.feature_model("eval_embedding")
        if output == "all" and not self._supports_embedding:
            raise NotImplementedError(
                "eval_embedding requires neighbor-graph access to both a learned "
                "descriptor and the input of a shared fitting output layer."
            )
        return self.prepare_charge_spin(nframes, charge_spin, feature_model=model)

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
            features = self._model.atomic_model.forward_common_embedding_graph(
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
