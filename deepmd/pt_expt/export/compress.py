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
)
from deepmd.pt_expt.export.serialization import (
    deserialize_to_file,
    serialize_from_file,
    serialize_model,
)
from deepmd.pt_expt.export.snapshot import (
    compressed_export_unsupported_reason,
    deployment_lower,
)
from deepmd.pt_expt.model.graph_lower import (
    model_supports_embedding,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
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
    # The source program fixes whether neighbors are selected. A graph
    # can specialize to the target's compact ABI during AOTI export.
    lower_kind = model_dict.get("lower_input_kind", "auto")
    if lower_kind in ("graph", CANONICAL_LOWER_KIND):
        lower_kind = "auto" if output.endswith(".pt2") else "graph"
    return compress_model(
        model,
        output,
        lower_kind=lower_kind,
        stride=stride,
        extrapolate=extrapolate,
        check_frequency=check_frequency,
        training_script=training_script,
        min_nbor_dist=saved_min_nbor_dist,
        model_def_script=model_dict.get("model_def_script"),
        do_atomic_virial=model_dict.get("do_atomic_virial", False),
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
    do_atomic_virial: bool = False,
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
        Include the per-atom virial correction for a neighbor-list program.
        Graph programs always include this correction.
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
    form = deployment_lower(model, lower_kind, prefer_graph=True)
    model.atomic_model.check_compression_features()
    min_nbor_dist = resolve_min_nbor_dist(
        model,
        UpdateSel(),
        training_script,
        saved=min_nbor_dist,
        recompute=recompute_min_nbor_dist,
    )

    # ``enable_compression`` reads the value off the model, so a descriptor
    # that ignores it still needs a number there. That placeholder stays local
    # to the call: afterwards the model carries a measured distance or none.
    model.min_nbor_dist = 0.0 if min_nbor_dist is None else min_nbor_dist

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
    # Full-neighborhood models export their tables directly. Other models
    # can lose their graph implementation when tabulation is enabled.
    original = (
        None if model.atomic_model.requires_full_neighbor_list() else model.serialize()
    )

    log.info("Enabling compression...")
    model.enable_compression(
        extrapolate,
        stride,
        stride * 10,
        check_frequency,
    )
    model.min_nbor_dist = min_nbor_dist

    compressed = serialize_model(model, model_def_script)
    if biases:
        compressed["@variables"] = {"unfolded_bias": biases}

    # A table without an exportable operator belongs only in model.json.
    # Keep the original equations on the chosen input layout. Replacing a
    # graph by a bounded neighbor list can change both energies and forces.
    trace_original = form == "nlist" or (
        original is not None
        and deployment_lower(model, "auto", prefer_graph=True) == "nlist"
    )
    if trace_original:
        # Feature availability follows the stored descriptor. Its lookup
        # tables can be absent from the program that evaluates the energy.
        compressed["supports_embedding"] = model_supports_embedding(model)
    log.info("Exporting compressed model...")
    keys = deserialize_to_file(
        output,
        {
            "model": original,
            "model_def_script": model_def_script,
            "lower_input_kind": form,
        }
        if trace_original
        else compressed,
        model_json_override=compressed if trace_original else None,
        do_atomic_virial=do_atomic_virial,
        lower_kind="nlist" if form == "nlist" else lower_kind,
        with_comm=with_comm,
    )
    log.info("Compressed model saved to %s", output)
    return keys
