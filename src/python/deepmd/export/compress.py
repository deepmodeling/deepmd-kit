# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build and export compressed inference models."""

from __future__ import (
    annotations,
)

import logging
import math
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
    save_dp_model,
)
from deepmd.export import (
    resolve_export_path,
    with_default_suffix,
)
from deepmd.files import (
    check_output_paths,
)
from deepmd.loggers import (
    log_destinations,
)
from deepmd.pretrained import (
    is_portable_model,
    resolve_model_path,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.model.base_model import BaseModel as BaseModelDP
    from deepmd.dpmodel.neighbor.neighbor_stat import (
        NeighborStat,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )

log = logging.getLogger(__name__)


def can_auto_compress(model: BaseModel) -> bool:
    """Select stat-free compression only when both snapshot and export are supported."""
    from deepmd.execution.contract import (
        ModelParts,
    )

    if model.compression_needs_min_nbor_dist():
        return False
    parts = ModelParts.resolve(model.atomic_model)
    if parts is None:
        return False
    # A descriptor without a statistics pass need not implement compression.
    descriptor = parts.learned.descriptor
    check = getattr(descriptor, "auto_compression_ineligibility_reason", None)
    if check is None or getattr(descriptor, "compress", False):
        return False
    from deepmd.export.snapshot import (
        compressed_export_unsupported_reason,
    )

    reason = compressed_export_unsupported_reason(model) or check()
    if reason is not None:
        log.warning(
            "Automatic compression is unavailable: %s Freezing without compression.",
            reason,
        )
        return False
    return True


def _check_tabulation(output: str, training_script: str | None, stride: float) -> None:
    if not math.isfinite(stride) or stride <= 0:
        raise ValueError(f"Expected a finite positive table stride, got {stride!r}.")
    if training_script is not None:
        check_output_paths([output], [training_script])


def compress_file(
    input_file: str,
    output: str,
    *,
    stride: float = 0.01,
    extrapolate: int = 5,
    check_frequency: int = -1,
    training_script: str | None = None,
    recompute_min_nbor_dist: bool = False,
) -> list[str]:
    """Compress one portable model or deployment archive and return citation keys.

    Portable files use the NumPy model without importing PyTorch. Each file
    family preserves its neighborhood and defaults to its own output format
    when the destination has no suffix.
    """
    source = resolve_model_path(
        input_file, suffixes=(".dp", ".yaml", ".yml", ".pt2", ".pte")
    )
    portable = is_portable_model(source)
    output = with_default_suffix(output, ".dp" if portable else Path(source).suffix)
    check_output_paths([output, *log_destinations()], [source])
    if portable:
        _check_tabulation(output, training_script, stride)
        if not is_portable_model(output):
            raise ValueError(
                "Choose .dp, .yaml or .yml for a compressed portable model."
            )
        if recompute_min_nbor_dist:
            raise ValueError(
                "--recompute-min-nbor-dist requires a .pte or .pt2 archive."
            )
        from deepmd.dpmodel.model.base_model import (
            model_uses_bounded_neighbors,
        )
        from deepmd.dpmodel.neighbor.neighbor_stat import (
            NeighborStat,
        )

        record = load_dp_model(source)
        model = deserialize_model(record)
        model.min_nbor_dist = _resolve_min_nbor_dist(
            model, NeighborStat, training_script, output
        )
        _tabulate(model, extrapolate, stride, check_frequency)
        # Portable evaluation consumes the tables on either neighborhood.
        record.pop("auxiliary_tables", None)
        record["lower_input_kind"] = "graph"
        record["bounded_neighbors"] = model_uses_bounded_neighbors(model)
        record["model"] = model.serialize()
        if model.min_nbor_dist is not None:
            record["min_nbor_dist"] = model.min_nbor_dist
        save_dp_model(output, record)
        log.info("Compressed model saved to %s", output)
        return []

    if not source.endswith((".pte", ".pt2")):
        raise ValueError(
            f"dp compress requires .pte or .pt2 files, got {source!r}. "
            "To compress a training checkpoint, use dp freeze --compress -c MODEL.pt."
        )
    from deepmd.execution.bindings.records import (
        deserialize_export_model,
    )
    from deepmd.execution.programs.archive import (
        read_archive,
    )

    model_dict = read_archive(source).model_record()
    model = deserialize_export_model(
        model_dict, restore_network=bool(model_dict.get("auxiliary_tables"))
    )
    return compress_model(
        model,
        output,
        stride=stride,
        extrapolate=extrapolate,
        check_frequency=check_frequency,
        training_script=training_script,
        model_def_script=model_dict.get("model_def_script"),
        do_atomic_virial=model_dict["do_atomic_virial"],
        recompute_min_nbor_dist=recompute_min_nbor_dist,
    )


def compress_model(
    model: BaseModel,
    output: str,
    *,
    stride: float = 0.01,
    extrapolate: int = 5,
    check_frequency: int = -1,
    training_script: str | None = None,
    min_nbor_dist: float | None = None,
    model_def_script: dict | None = None,
    do_atomic_virial: bool = True,
    lower_kind: str = "auto",
    with_comm: bool = True,
    recompute_min_nbor_dist: bool = False,
) -> list[str]:
    """Tabulate a private PyTorch model in place and export it for inference.

    Parameters
    ----------
    model
        Loaded model for inference. Compression can prevent further training.
    output
        Destination ``.pte`` or ``.pt2`` file.
    stride
        Uniform spacing of the first compression table.
    extrapolate
        Scale of the extrapolation region for models that require it.
    check_frequency
        SE stores this value as metadata without periodic range checks.
        DPA4C ignores it.
    training_script
        Training configuration used when neighbor statistics are required
        but absent from the model and ``min_nbor_dist``.
    min_nbor_dist
        Fallback minimum neighbor distance from artifact metadata.
    model_def_script
        Training model configuration to preserve in the exported artifact.
    do_atomic_virial
        Preserve the source program's per-atom virial request.
    lower_kind
        Input layout requested by the caller. Compression preserves the
        selected neighborhood, including any limit on the neighbor count.
    with_comm
        Whether to include a communication artifact for cross-rank models.
    recompute_min_nbor_dist
        Ignore any stored distance and measure it from the training data.
        Requires ``training_script``. Only applies to a model whose
        compression consumes the statistic; it is ignored, with a warning,
        for one that tabulates over an analytically bounded domain.

    Returns
    -------
    list[str]
        Method citation keys of the compressed model.
    """
    from deepmd.execution.bindings.records import (
        serialize_model,
        unfolded_bias,
    )
    from deepmd.execution.contract import (
        model_supports_embedding,
    )
    from deepmd.execution.neighbor.statistics import (
        NeighborStat,
    )
    from deepmd.execution.runtime import (
        torch,
    )
    from deepmd.export.serialization import (
        export_model_record,
    )

    # === Step 1. Resolve the domain required by the compression tables. ===
    output = resolve_export_path(output)
    _check_tabulation(output, training_script, stride)
    source_features = model_supports_embedding(model)
    if lower_kind == "nlist":
        model.restore_neighborhood(bounded=True)
    model.atomic_model.check_compression_features()
    model.min_nbor_dist = _resolve_min_nbor_dist(
        model,
        NeighborStat,
        training_script,
        output,
        saved=min_nbor_dist,
        recompute=recompute_min_nbor_dist,
    )

    # === Step 2. Fold deployment constants and build the compressed snapshot. ===
    # The vacuum reference must be resolved before a charge-conditioned
    # descriptor specializes its tables to the deployment charge state.
    model.eval()
    biases = unfolded_bias(model)
    with torch.no_grad():
        model.fold_vacuum_reference()

    _tabulate(model, extrapolate, stride, check_frequency)
    compressed = serialize_model(model, model_def_script, unfolded_bias=biases)

    # A conversion-only record restores the network for both deployment
    # and feature evaluation. Geometric tables can run without a fused kernel.
    if compressed["bounded_neighbors"] or any(
        getattr(module, "auxiliary_tables", False) for module in model.modules()
    ):
        compressed["auxiliary_tables"] = True
        log.info(
            "The deployment program evaluates the embedding network. "
            "Its portable record also stores the compression tables."
        )
    # Both the stored descriptor and the evaluation network must support
    # the source's feature interface.
    compressed["supports_embedding"] = (
        source_features and compressed["supports_embedding"]
    )
    log.info("Exporting compressed model...")
    keys = export_model_record(
        output,
        compressed,
        do_atomic_virial=do_atomic_virial,
        lower_kind=lower_kind,
        with_comm=with_comm,
    )
    log.info("Compressed model saved to %s", output)
    return keys


def _tabulate(
    model: BaseModelDP, extrapolate: int, stride: float, check_frequency: int
) -> None:
    """Use ten times the training-domain spacing in the extrapolation region."""
    log.info("Tabulating model functions for compression.")
    model.enable_compression(extrapolate, stride, stride * 10, check_frequency)


def _resolve_min_nbor_dist(
    model: BaseModelDP,
    statistics: type[NeighborStat],
    training_script: str | None,
    output: str,
    *,
    saved: float | None = None,
    recompute: bool = False,
) -> float | None:
    """Measure distances only for tables whose domain depends on training data."""
    minimum = model.get_min_nbor_dist()
    if minimum is None:
        minimum = saved
    if not model.compression_needs_min_nbor_dist():
        if recompute:
            log.warning(
                "--recompute-min-nbor-dist does not apply to this model. "
                "Its tabulation domain is fixed analytically."
            )
        return minimum
    if minimum is not None and not recompute:
        log.info("Using the stored minimum neighbor distance: %f", minimum)
        return minimum
    if training_script is None:
        if recompute:
            raise ValueError(
                "Recomputing the minimal neighbor distance requires "
                "the training script and data (via -t, --training-script)."
            )
        raise ValueError(
            "The model does not have a minimum neighbor distance. "
            "Pass training_script in Python or run dp compress -i MODEL -t INPUT.json "
            "with access to the training data. For a checkpoint, first run "
            "dp freeze without --compress."
        )
    log.info("Measuring the minimum neighbor distance from training data.")
    return _measure_min_nbor_dist(training_script, statistics, output)


def _measure_min_nbor_dist(
    training_script: str, statistics: type[NeighborStat], output: str
) -> float:
    from deepmd.config.compat import (
        data_sections,
    )
    from deepmd.config.input import (
        j_loader,
    )
    from deepmd.config.presets import (
        expand_model_preset,
    )
    from deepmd.data.paths import (
        system_files,
    )
    from deepmd.data.sources import (
        DataSelection,
    )

    config = data_sections(j_loader(training_script))
    training = config["training"]
    if "data_dict" in training:
        raise ValueError(
            "Compression requires a single-task training script. Supply the "
            "training data and type map of the exported head."
        )
    model = expand_model_preset(config.get("model", {}))
    selection = DataSelection(training["training_data"])
    outputs = [output, *log_destinations()]
    check_output_paths(outputs, system_files(selection.systems, outputs=outputs))
    data = selection.neighbor_data(model.get("type_map"))
    return float(statistics.minimum_distance(data))
