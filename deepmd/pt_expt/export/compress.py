# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build and export compressed pt_expt inference models."""

import logging
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.common import (
    to_numpy_array,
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


def _measure_min_nbor_dist(training_script: str) -> float:
    """Measure the minimal neighbor distance from the training data.

    This is a dense all-pairs pass over every frame, so callers run it only
    when the tabulation actually consumes the statistic.

    Returns
    -------
    float
        The shortest neighbor distance in the training data.
    """
    from deepmd.common import (
        j_loader,
    )
    from deepmd.config.compat import (
        update_deepmd_input,
    )
    from deepmd.data.system import (
        get_neighbor_stat_data,
    )
    from deepmd.pt_expt.neighbor.selection import (
        UpdateSel,
    )

    jdata = update_deepmd_input(j_loader(training_script))
    train_data = get_neighbor_stat_data(
        jdata["training"]["training_data"], jdata["model"].get("type_map")
    )
    return UpdateSel().get_min_nbor_dist(train_data)


def compress_file(
    input_file: str,
    output: str,
    *,
    stride: float,
    extrapolate: int,
    check_frequency: int,
    training_script: str | None,
    recompute_min_nbor_dist: bool,
    fitting_precision: str = "auto",
) -> list[str]:
    """Compress a frozen model while preserving the source neighborhood."""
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
        recompute_min_nbor_dist=recompute_min_nbor_dist,
        fitting_precision=fitting_precision,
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
    lower_kind: str = "auto",
    with_comm: bool = True,
    recompute_min_nbor_dist: bool = False,
    fitting_precision: str = "auto",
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
    fitting_precision
        Requested DPA4C fitting arithmetic, as in :func:`deserialize_to_file`.

    Returns
    -------
    list[str]
        Method citation keys of the compressed model.
    """
    # === Step 1. Resolve the domain required by the compression tables. ===
    form = deployment_lower(model, lower_kind, prefer_graph=True)
    model.atomic_model.check_compression_features()
    # Branch on whether compression consumes the statistic: measuring it is a
    # dense all-pairs pass over the training data, so a model whose tabulation
    # domain is fixed analytically never scans.
    # A distance on the model wins over one recovered from artifact metadata.
    saved_min_nbor_dist = model.get_min_nbor_dist()
    if saved_min_nbor_dist is None:
        saved_min_nbor_dist = min_nbor_dist

    if model.compression_needs_min_nbor_dist():
        if recompute_min_nbor_dist:
            log.info(
                "Recompute the minimal neighbor distance from the training "
                "data, ignoring the one saved in the model."
            )
            if training_script is None:
                raise ValueError(
                    "Recomputing the minimal neighbor distance requires the "
                    "training script and data (via -t,--training-script)."
                )
            min_nbor_dist = _measure_min_nbor_dist(training_script)
        elif saved_min_nbor_dist is not None:
            min_nbor_dist = saved_min_nbor_dist
        else:
            log.info(
                "Minimal neighbor distance is not saved in the model, "
                "compute it from the training data."
            )
            if training_script is None:
                raise ValueError(
                    "The model does not have a minimum neighbor distance. "
                    "Provide training_script to compression, or freeze without "
                    "--compress and then run 'dp --pt-expt compress -i model.pte "
                    "-o compressed.pte -t INPUT.json' with the training script "
                    "and data."
                )
            min_nbor_dist = _measure_min_nbor_dist(training_script)
    else:
        if recompute_min_nbor_dist:
            log.warning(
                "--recompute-min-nbor-dist does not apply to this model: its "
                "tabulation domain is fixed analytically, so no neighbor "
                "statistics are measured. Ignoring the flag."
            )
        else:
            log.info(
                "The model tabulates over an analytically bounded domain; "
                "skipping the neighbor statistics."
            )
        # Carry a measured distance through untouched; leave it absent when
        # the model has none, rather than inventing one.
        min_nbor_dist = saved_min_nbor_dist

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
    from deepmd.pt_expt.kernels.tabulate_ops import (
        ensure_fake_registered,
    )

    ensure_fake_registered()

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
        lower_kind="nlist" if form == "nlist" else lower_kind,
        with_comm=with_comm,
        fitting_precision=fitting_precision,
    )
    log.info("Compressed model saved to %s", output)
    return keys
