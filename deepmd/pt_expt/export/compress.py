# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build and export compressed inference models."""

import logging
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.compression.domain import (
    resolve_min_nbor_dist,
)
from deepmd.dpmodel.model.expert_merge import (
    learned_atomic_models,
)
from deepmd.dpmodel.serialization import (
    read_saved_min_nbor_dist,
)
from deepmd.pt_expt.export.archive import (
    deserialize_export_model,
    restore_neighborhood,
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
    serialize_model,
)
from deepmd.pt_expt.export.snapshot import (
    compressed_export_unsupported_reason,
)
from deepmd.pt_expt.model.graph_lower import (
    model_supports_embedding,
)
from deepmd.pt_expt.neighbor.selection import (
    UpdateSel,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.model.model import (
        BaseModel,
    )

log = logging.getLogger(__name__)


def can_auto_compress(model: "BaseModel") -> bool:
    """Select stat-free compression only when both snapshot and export are supported."""
    if model.compression_needs_min_nbor_dist():
        return False
    parts = model.atomic_model.fused_decomposition()
    if parts is None or parts[0] is None:
        return False
    # A descriptor without a statistics pass need not implement compression.
    descriptor = parts[0].descriptor
    check = getattr(descriptor, "auto_compression_ineligibility_reason", None)
    if check is None or getattr(descriptor, "compress", False):
        return False
    reason = compressed_export_unsupported_reason(model) or check()
    if reason is not None:
        log.warning(
            "Automatic compression is unavailable: %s Freezing without compression.",
            reason,
        )
        return False
    return True


def compress_file(
    input_file: str,
    output: str,
    *,
    stride: float,
    extrapolate: int,
    check_frequency: int,
    training_script: str | None,
    recompute_min_nbor_dist: bool,
) -> list[str]:
    """Compress a frozen model while preserving its neighborhood and outputs."""
    model_dict = serialize_from_file(input_file)
    model = deserialize_export_model(
        model_dict, restore_network=bool(model_dict.get("auxiliary_tables"))
    )
    saved_min_nbor_dist, source = read_saved_min_nbor_dist(model, model_dict)
    if saved_min_nbor_dist is not None and not recompute_min_nbor_dist:
        log.info(
            f"Minimal neighbor distance read from {source}: {saved_min_nbor_dist:f}"
        )
    return compress_model(
        model,
        output,
        stride=stride,
        extrapolate=extrapolate,
        check_frequency=check_frequency,
        training_script=training_script,
        min_nbor_dist=saved_min_nbor_dist,
        model_def_script=model_dict.get("model_def_script"),
        do_atomic_virial=model_dict["do_atomic_virial"],
        recompute_min_nbor_dist=recompute_min_nbor_dist,
    )


def compress_model(
    model: "BaseModel",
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
    """Compress a loaded model and export its inference artifact.

    Parameters
    ----------
    model
        Model whose parameters and output statistics are loaded.
    output
        Destination ``.pte`` or ``.pt2`` file.
    stride
        Uniform spacing of the first compression table.
    extrapolate
        Scale of the extrapolation region for models that require it.
    check_frequency
        Frequency of table overflow checks.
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
    # === Step 1. Resolve the domain required by the compression tables. ===
    source_features = model_supports_embedding(model)
    if lower_kind == "nlist":
        restore_neighborhood(model, bounded=True)
    model.atomic_model.check_compression_features()
    model.min_nbor_dist = resolve_min_nbor_dist(
        model,
        UpdateSel(),
        training_script,
        saved=min_nbor_dist,
        recompute=recompute_min_nbor_dist,
    )

    # === Step 2. Fold deployment constants and build the compressed snapshot. ===
    # The vacuum reference must be resolved before a charge-conditioned
    # descriptor specializes its tables to the deployment charge state.
    model.eval()
    # A constant reference is absorbed into the fitting bias. Only these
    # per-type offsets are irreversibly rounded by the deployment fold.
    biases = {
        str(index): to_numpy_array(part.fitting_net.bias_atom_e).copy()
        for index, part in enumerate(learned_atomic_models(model.atomic_model))
        if part.fitting_net.needs_vacuum_descriptor()
        and part.fitting_net.uniform_conditioning()
    }
    with torch.no_grad():
        model.fold_vacuum_reference()

    log.info("Enabling compression...")
    model.enable_compression(
        extrapolate,
        stride,
        stride * 10,
        check_frequency,
    )

    compressed = serialize_model(model, model_def_script)
    if biases:
        compressed["@variables"] = {"unfolded_bias": biases}

    # Bounded programs and full-neighborhood programs without a fused
    # evaluator retain the network and store the tables for conversion.
    if compressed["bounded_neighbors"] or any(
        not supported()
        for module in model.modules()
        if (supported := getattr(module, "supports_fused_compression", None))
    ):
        compressed["auxiliary_tables"] = True
    # Both the stored descriptor and the evaluation network must support
    # the source's feature interface.
    compressed["supports_embedding"] = (
        source_features and compressed["supports_embedding"]
    )
    log.info("Exporting compressed model...")
    keys = deserialize_to_file(
        output,
        compressed,
        do_atomic_virial=do_atomic_virial,
        lower_kind=lower_kind,
        with_comm=with_comm,
    )
    log.info("Compressed model saved to %s", output)
    return keys
