# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training entrypoint for the pt_expt backend."""

import argparse
import logging
import os
from copy import (
    deepcopy,
)
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.data.config import (
    DataConfig,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.paths import (
    process_systems,
)
from deepmd.data.stat_file import (
    StatFileSpec,
)
from deepmd.data.system import (
    DeepmdDataSystem,
    get_data,
)
from deepmd.dpmodel.train import (
    AbstractTrainEntrypoint,
    TrainEntrypointOptions,
    TrainingTaskConfig,
    make_task_maps,
    print_data_summaries,
)
from deepmd.dpmodel.train.entrypoint import (
    update_neighbor_stat,
    validate_training_backend,
)
from deepmd.dpmodel.train.task_sampling import (
    task_sampling_mode,
)
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.loggers.summary import SummaryPrinter as BaseSummaryPrinter
from deepmd.pt_expt.checkpoint import (
    apply_pt_checkpoint_defaults,
    normalize_pt_model_params,
)
from deepmd.pt_expt.train.checkpoint import (
    TrainingSource,
)
from deepmd.utils import random as dp_random
from deepmd.utils.bibliography import (
    log_citations,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.train.training import (
        Trainer,
    )


log = logging.getLogger(__name__)

_PT_EXPT_MODEL_SUFFIXES = (".pt", ".pte", ".pt2")


def _ensure_pt_expt_model_suffix(model_path: str | None) -> str | None:
    """Append the default checkpoint suffix when a model path is a prefix."""
    if model_path is not None and not model_path.endswith(_PT_EXPT_MODEL_SUFFIXES):
        return f"{model_path}.pt"
    return model_path


def _update_changed_model_tensors(
    target_state_dict: dict[str, Any],
    source_state_dict: dict[str, Any],
) -> None:
    """Copy changed tensors into an existing state dict without breaking aliases."""
    import torch

    for key, source_value in source_state_dict.items():
        if key == "_extra_state":
            continue
        if key not in target_state_dict:
            target_state_dict[key] = (
                source_value.detach().clone()
                if torch.is_tensor(source_value)
                else source_value
            )
            continue
        target_value = target_state_dict[key]
        if torch.is_tensor(target_value) and torch.is_tensor(source_value):
            # The checkpoint keeps the device it was loaded to.
            source_value = source_value.to(target_value.device)
            if (
                target_value.shape == source_value.shape
                and target_value.dtype == source_value.dtype
            ):
                if not torch.equal(target_value, source_value):
                    target_value.copy_(source_value)
            else:
                target_state_dict[key] = source_value.detach().clone()
        elif target_value != source_value:
            target_state_dict[key] = source_value


def _build_data_system(
    dataset_params: DataConfig,
    type_map: list[str],
    seed: int | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> Any:
    """Bind native LMDB batching to the common grouped-data factory."""
    if seed is None and world_size > 1:
        seed = 0

    def build_lmdb(
        path: str, batch_size: int | str, auto_prob: str | None
    ) -> LmdbDataSystem:
        return LmdbDataSystem(
            lmdb_path=path,
            type_map=type_map,
            batch_size=batch_size,
            auto_prob_style=auto_prob,
            seed=seed,
            rank=rank,
            world_size=world_size,
        )

    return get_data(
        dataset_params, 0, type_map, None, lmdb_factory=build_lmdb, seed=seed
    )


def get_trainer(
    config: dict[str, Any],
    init_model: str | None = None,
    restart_model: str | None = None,
    finetune_model: str | None = None,
    finetune_links: dict | None = None,
    shared_links: dict | None = None,
    *,
    source: TrainingSource | None = None,
) -> "Trainer":
    """Build a trainer from a normalized configuration."""
    import torch.distributed as dist

    from deepmd.pt_expt.train.training import (
        Trainer,
    )

    training_params = config["training"]
    validate_training_backend(
        training_params, "pt_expt", optimizer=config.get("optimizer")
    )
    multi_task = "model_dict" in config["model"]

    task_sampling_mode(
        training_params, len(config["model"]["model_dict"]) if multi_task else 1
    )

    if any(path is not None for path in (init_model, restart_model, finetune_model)):
        if source is not None:
            raise ValueError("Specify either a training source or a checkpoint path.")
        source = TrainingSource.load(
            init_model=init_model,
            restart_model=restart_model,
            finetune_model=finetune_model,
        )
        if source is not None and source.mode != "finetune":
            apply_pt_checkpoint_defaults(config["model"], source.model_params)
    if source is not None and source.mode == "finetune" and finetune_links is None:
        raise ValueError("Fine-tuning requires finetune_links from get_finetune_rules.")

    data_seed = training_params.get("seed")
    is_distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_distributed else 0
    world_size = dist.get_world_size() if is_distributed else 1
    if data_seed is not None:
        seed32 = data_seed % (2**32)
        dp_random.seed([rank, seed32] if is_distributed else seed32)

    def factory(
        task_config: TrainingTaskConfig,
    ) -> tuple[DeepmdDataSystem | LmdbDataSystem, Any | None, StatFileSpec]:
        type_map = list(task_config.model_params["type_map"])
        train_data = _build_data_system(
            task_config.training_data_params,
            type_map,
            seed=data_seed,
            rank=rank,
            world_size=world_size,
        )
        validation_data = None
        if task_config.validation_data_params is not None:
            validation_data = _build_data_system(
                dict(task_config.validation_data_params), type_map, seed=data_seed
            )
        return (
            train_data,
            validation_data,
            task_config.stat_file_spec,
        )

    train_data_map, validation_data_map, stat_file_spec_map = make_task_maps(
        config, factory
    )
    print_data_summaries(train_data_map, validation_data_map)
    if multi_task:
        train_data = train_data_map
        validation_data = validation_data_map
        stat_file_spec = stat_file_spec_map
    else:
        task_key = next(iter(train_data_map))
        train_data = train_data_map[task_key]
        validation_data = validation_data_map[task_key]
        stat_file_spec = stat_file_spec_map[task_key]

    return Trainer(
        config,
        train_data,
        stat_file_spec=stat_file_spec,
        validation_data=validation_data,
        source=source,
        finetune_links=finetune_links,
        shared_links=shared_links,
    )


class SummaryPrinter(BaseSummaryPrinter):
    """Summary printer for pt_expt."""

    def is_built_with_cuda(self) -> bool:
        """Check if PyTorch was built with CUDA."""
        import torch

        return torch.version.cuda is not None

    def is_built_with_rocm(self) -> bool:
        """Check if PyTorch was built with ROCm."""
        import torch

        return torch.version.hip is not None

    def get_compute_device(self) -> str:
        """Get the selected compute device."""
        from deepmd.pt_expt.runtime import (
            env,
        )

        return str(env.DEVICE)

    def get_ngpus(self) -> int:
        """Get the number of visible CUDA devices."""
        import torch

        return torch.cuda.device_count()

    def get_backend_info(self) -> dict:
        """Get backend information."""
        import torch

        return {
            "Backend": "PyTorch Experimental",
            "PT Ver": f"v{torch.__version__}-g{torch.version.git_version[:11]}",
        }

    def get_device_name(self) -> str | None:
        """Return the current CUDA device name when available."""
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(torch.cuda.current_device())
        return None


class PTExptTrainEntrypoint(AbstractTrainEntrypoint):
    """pt_expt implementation of the common training entrypoint pipeline."""

    backend = "pt_expt"

    def __init__(self) -> None:
        self.source: TrainingSource | None = None
        self.finetune_links: dict[str, Any] | None = None
        self.shared_links: dict[str, Any] | None = None
        self._owns_process_group = False

    def prepare_options(
        self,
        options: TrainEntrypointOptions,
    ) -> TrainEntrypointOptions:
        """Normalize checkpoint prefixes accepted by the train CLI."""
        return replace(
            options,
            init_model=_ensure_pt_expt_model_suffix(options.init_model),
            restart=_ensure_pt_expt_model_suffix(options.restart),
        )

    def preprocess_config(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
    ) -> dict[str, Any]:
        """Register training inputs and resolve task and checkpoint settings."""
        self.finetune_links = None
        self.shared_links = None

        self.source = TrainingSource.load(
            init_model=options.init_model,
            restart_model=options.restart,
            finetune_model=options.finetune,
            use_pretrain_script=options.use_pretrain_script,
        )
        inherited = self.source is not None and self.source.inherit_model
        if inherited:
            if not self.source.model_params:
                raise ValueError(
                    f"Cannot use --use-pretrain-script without model parameters "
                    f"in '{self.source.path}'."
                )
            self.shared_links = self.source.shared_links

        # Expanded checkpoint scripts without a link map need the input
        # references to identify shared components and their sharing levels.
        if self.is_multi_task(config) and self.shared_links is None:
            from deepmd.pt_expt.train.multi_task import (
                preprocess_shared_params,
            )

            config["model"], self.shared_links = preprocess_shared_params(
                config["model"]
            )
        if inherited:
            config["model"] = normalize_pt_model_params(
                deepcopy(self.source.model_params)
            )
        if "RANDOM" in config["model"].get("model_dict", {}):
            raise ValueError("Model name can not be 'RANDOM' in multi-task mode!")

        if inherited or self.source is None:
            return config
        if self.source.mode == "finetune":
            from deepmd.pt_expt.train.finetune import (
                get_finetune_rules,
            )

            config["model"], self.finetune_links = get_finetune_rules(
                self.source,
                config["model"],
                model_branch=options.model_branch,
                change_model_params=options.use_pretrain_script,
            )
        else:
            # Omitted property fields depend on the original checkpoint before
            # argcheck inserts the defaults for a newly constructed model.
            apply_pt_checkpoint_defaults(config["model"], self.source.model_params)
        return config

    def update_neighbor_stat(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        *,
        multi_task: bool,
    ) -> tuple[dict[str, Any], float | dict[str, float | None] | None]:
        """Update pt_expt descriptor selections from neighbor statistics."""
        from deepmd.pt_expt.model import (
            BaseModel,
        )

        return update_neighbor_stat(config, BaseModel.update_sel, multi_task=multi_task)

    def print_summary(self) -> None:
        """Print pt_expt backend summary."""
        if is_node_main_process():
            SummaryPrinter()()

    def setup_run(
        self,
        options: TrainEntrypointOptions,
        config: dict[str, Any],
    ) -> None:
        """Initialize pt_expt distributed training when launched by torchrun/srun."""
        self._owns_process_group = False
        if os.environ.get("LOCAL_RANK") is not None:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                return
            dist.init_process_group(backend="cuda:nccl,cpu:gloo")
            self._owns_process_group = True

    def teardown_run(
        self,
        options: TrainEntrypointOptions,
        config: dict[str, Any],
    ) -> None:
        """Destroy the pt_expt distributed process group if this entrypoint made one."""
        if not self._owns_process_group:
            return
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        self._owns_process_group = False

    def run_training(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        neighbor_stat: Any,
    ) -> None:
        """Build and run the pt_expt trainer."""
        trainer = get_trainer(
            config,
            source=self.source,
            finetune_links=self.finetune_links,
            shared_links=self.shared_links,
        )
        self.source = None
        trainer.trace_output.check_paths(Path(options.input_file), Path(options.output))
        # Persist the neighbor statistic on the model so that `dp compress`
        # reads it from the checkpoint instead of rescanning the training data.
        if isinstance(neighbor_stat, dict):
            for task_key, task_min_nbor_dist in neighbor_stat.items():
                trainer.model[task_key].min_nbor_dist = task_min_nbor_dist
        elif neighbor_stat is not None:
            trainer.model.min_nbor_dist = neighbor_stat
        trainer.run()


def train(
    input_file: str,
    init_model: str | None = None,
    restart: str | None = None,
    finetune: str | None = None,
    model_branch: str = "",
    use_pretrain_script: bool = False,
    skip_neighbor_stat: bool = False,
    output: str = "out.json",
) -> None:
    """Run training with the pt_expt backend.

    Parameters
    ----------
    input_file : str
        Path to the JSON configuration file.
    init_model : str or None
        Path to a checkpoint to initialise weights from.
    restart : str or None
        Path to a checkpoint to restart training from.
    finetune : str or None
        Path to a pretrained checkpoint to fine-tune from.
    model_branch : str
        Branch to select from a multi-task pretrained model.
    use_pretrain_script : bool
        If True, copy descriptor/fitting params from the pretrained model.
    skip_neighbor_stat : bool
        Skip neighbour statistics calculation.
    output : str
        Where to dump the normalised config.
    """
    PTExptTrainEntrypoint().run(
        TrainEntrypointOptions(
            input_file=input_file,
            output=output,
            init_model=init_model,
            restart=restart,
            finetune=finetune,
            model_branch=model_branch,
            use_pretrain_script=use_pretrain_script,
            skip_neighbor_stat=skip_neighbor_stat,
        )
    )


def freeze(
    model: str,
    output: str = "frozen_model",
    head: str | None = None,
    lower_kind: str = "auto",
    *,
    with_comm: bool = True,
    compress: bool = False,
    fitting_precision: str = "auto",
) -> None:
    """Freeze a pt_expt checkpoint into a .pte/.pt2 exported model.

    Parameters
    ----------
    model : str
        Path to the checkpoint file (.pt).
    output : str
        Output path. Without an explicit ``.pte`` or ``.pt2`` suffix, graph
        inputs select ``.pt2`` and bounded neighbor lists select ``.pte``.
    head : str or None
        Head to freeze in multi-task mode.
    lower_kind : str
        ``"auto"`` uses a graph when available. ``"graph"`` requests a complete
        cutoff neighborhood. ``"nlist"`` is valid only for models that support
        selection-limited neighbor lists.
    with_comm : bool, optional
        Include a communication artifact for models with cross-rank message
        passing, by default True. Disable for single-process inference.
    compress : bool, optional
        Compress the loaded model before export, by default False. Uses the
        default settings of ``dp compress`` and selects the accelerated graph
        schema for eligible ``.pt2`` models without compiling an intermediate
        artifact.
    fitting_precision : str, optional
        Fitting arithmetic for compressed DPA4C exports, as in
        :func:`deepmd.pt_expt.export.serialization.deserialize_to_file`.
    """
    from deepmd.pt_expt.export.checkpoint import (
        export_checkpoint,
    )

    keys = export_checkpoint(
        model,
        output,
        head=head,
        lower_kind=lower_kind,
        with_comm=with_comm,
        compress=compress,
        fitting_precision=fitting_precision,
    )
    log_citations(keys)


def change_bias(
    input_file: str,
    mode: str = "change",
    bias_value: list | None = None,
    datafile: str | None = None,
    system: str = ".",
    numb_batch: int = 0,
    model_branch: str | None = None,
    output: str | None = None,
) -> None:
    """Change the output bias of a pt_expt model.

    Parameters
    ----------
    input_file : str
        Path to the model file (.pt training checkpoint).
    mode : str
        ``"change"`` or ``"set"``.
    bias_value : list or None
        User-defined bias values (one per type).
    datafile : str or None
        File listing data system paths.
    system : str
        Data system path (used when *datafile* is None).
    numb_batch : int
        Number of batches for statistics (0 = all).
    model_branch : str or None
        Branch name or alias for multi-task models.
    output : str or None
        Output file path.
    """
    if not input_file.endswith(".pt"):
        raise ValueError(
            "dp --pt-expt change-bias requires a .pt training checkpoint. "
            "Frozen .pte and .pt2 inputs are unsupported. Run dp --pt-expt "
            "change-bias on the original .pt checkpoint, then run "
            "dp --pt-expt freeze on the updated checkpoint."
        )

    if output is not None and output.endswith((".pte", ".pt2")):
        raise ValueError(
            "change-bias writes a training checkpoint. Use a .pt output, "
            "then run dp --pt-expt freeze to create a .pte or .pt2 model."
        )

    import torch

    from deepmd.common import (
        expand_sys_str,
    )
    from deepmd.dpmodel.common import (
        to_numpy_array,
    )
    from deepmd.dpmodel.loss import (
        EnergyLoss,
    )
    from deepmd.dpmodel.stats.samples import (
        make_stat_input,
    )
    from deepmd.dpmodel.train.data import (
        get_additional_data_requirement,
    )
    from deepmd.pt_expt.checkpoint import (
        load_pt_checkpoint,
        select_checkpoint_head,
    )
    from deepmd.pt_expt.model.checkpoint import (
        checkpoint_weights,
        restore_model_state,
    )
    from deepmd.pt_expt.model.state import (
        ModelState,
    )
    from deepmd.pt_expt.train.training import (
        model_change_out_bias,
    )

    if mode == "change":
        bias_adjust_mode = "change-by-statistic"
    elif mode == "set":
        bias_adjust_mode = "set-by-statistic"
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'change' or 'set'.")

    payload = load_pt_checkpoint(input_file)
    model_state_dict = checkpoint_weights(
        payload.get("model", payload), require_dialect=True
    )
    selected, _, branch = select_checkpoint_head(
        model_state_dict, model_branch, require_head=True
    )
    if branch is not None:
        log.info(f"Changing out bias for model {branch}.")
    model_to_change = restore_model_state(selected)
    type_map = model_to_change.get_type_map()

    if bias_value is not None:
        if "energy" not in model_to_change.model_output_type():
            raise ValueError("User-defined bias is only available for energy models!")
        if len(bias_value) != len(type_map):
            raise ValueError(
                f"The number of elements in the bias ({len(bias_value)}) must match "
                f"the number of types in type_map ({len(type_map)}): {type_map}."
            )
        old_bias = model_to_change.get_out_bias()
        bias_to_set = torch.tensor(
            bias_value, dtype=old_bias.dtype, device=old_bias.device
        ).view(old_bias.shape)
        model_to_change.set_out_bias(bias_to_set)
        log.info(
            f"Change output bias of {type_map!s} "
            f"from {to_numpy_array(old_bias).reshape(-1)!s} "
            f"to {to_numpy_array(bias_to_set).reshape(-1)!s}."
        )
    else:
        if datafile is not None:
            with open(datafile) as datalist:
                all_sys = datalist.read().splitlines()
        else:
            all_sys = expand_sys_str(system)
        data_systems = process_systems(all_sys)
        data = DeepmdDataSystem(
            systems=data_systems,
            batch_size=1,
            test_size=1,
            rcut=model_to_change.get_rcut(),
            type_map=type_map,
        )
        data.add_data_requirements(
            EnergyLoss(starter_learning_rate=1.0).label_requirement
        )
        data.add_data_requirements(get_additional_data_requirement(model_to_change))
        sampled_data = make_stat_input(data, numb_batch, one_pass=True)
        if not sampled_data:
            raise ValueError(
                "No frames available for bias fitting. Check --numb-batch "
                "and the numb_copy values in the selected systems."
            )
        model_to_change = model_change_out_bias(
            model_to_change,
            sampled_data,
            _bias_adjust_mode=bias_adjust_mode,
            preset_out_bias={},
        )

    output_path = (
        output if output is not None else input_file.replace(".pt", "_updated.pt")
    )
    # The wrapper names the tensors of the model as the checkpoint does,
    # so the other branches of a multi-task checkpoint stay as they are.
    wrapper = ModelState(
        model_to_change if branch is None else {branch: model_to_change}
    )
    _update_changed_model_tensors(model_state_dict, wrapper.state_dict())
    updated = (
        {**payload, "model": model_state_dict}
        if "model" in payload
        else model_state_dict
    )
    torch.save(updated, output_path)
    log.info(f"Saved model to {output_path}")


def main(args: list[str] | argparse.Namespace | None = None) -> None:
    """Entry point for the pt_expt backend CLI.

    Parameters
    ----------
    args : list[str] | argparse.Namespace | None
        Command-line arguments or pre-parsed namespace.
    """
    from deepmd.loggers.loggers import (
        set_log_handles,
    )
    from deepmd.main import (
        parse_args,
    )

    if not isinstance(args, argparse.Namespace):
        FLAGS = parse_args(args=args)
    else:
        FLAGS = args

    set_log_handles(
        FLAGS.log_level,
        Path(FLAGS.log_path) if FLAGS.log_path else None,
        mpi_log=None,
    )
    log.info("DeePMD-kit backend: pt_expt (PyTorch Exportable)")

    if FLAGS.command == "train":
        PTExptTrainEntrypoint().run(TrainEntrypointOptions.from_cli(**vars(FLAGS)))
    elif FLAGS.command == "freeze":
        freeze(
            model=FLAGS.checkpoint_folder,
            output=FLAGS.output,
            head=FLAGS.head,
            lower_kind=FLAGS.lower_kind,
            compress=FLAGS.compress,
            with_comm=not FLAGS.no_comm_artifact,
            fitting_precision=getattr(FLAGS, "fitting_precision", "auto"),
        )
    elif FLAGS.command == "change-bias":
        change_bias(
            input_file=FLAGS.INPUT,
            mode=FLAGS.mode,
            bias_value=FLAGS.bias_value,
            datafile=FLAGS.datafile,
            system=FLAGS.system,
            numb_batch=FLAGS.numb_batch,
            model_branch=FLAGS.model_branch,
            output=FLAGS.output,
        )
    elif FLAGS.command == "moe-merge":
        from deepmd.pt_expt.entrypoints.moe_merge import (
            moe_merge,
        )

        moe_merge(
            input_file=FLAGS.INPUT,
            output=FLAGS.output,
            elements=FLAGS.elements,
            charge_spin=FLAGS.charge_spin,
            head=FLAGS.head,
        )
    elif FLAGS.command == "compress":
        if FLAGS.head is not None:
            raise ValueError(
                "dp --pt-expt compress accepts a frozen .pte or .pt2 model with "
                "a single task. To select a task from a .pt checkpoint, use "
                "dp --pt-expt freeze --compress -c MODEL.pt --task NAME."
            )
        from deepmd.pt_expt.entrypoints.compress import (
            enable_compression,
        )

        enable_compression(
            input_file=FLAGS.input,
            output=FLAGS.output,
            stride=FLAGS.step,
            extrapolate=FLAGS.extrapolate,
            check_frequency=FLAGS.frequency,
            training_script=FLAGS.training_script,
            recompute_min_nbor_dist=FLAGS.recompute_min_nbor_dist,
            fitting_precision=getattr(FLAGS, "fitting_precision", "auto"),
        )
    else:
        raise RuntimeError(
            f"Unsupported command '{FLAGS.command}' for the pt_expt backend."
        )
