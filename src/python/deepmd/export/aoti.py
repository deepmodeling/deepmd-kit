# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor preparation and compiler policy for AOTInductor exports."""

from __future__ import (
    annotations,
)

import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
)
from deepmd.execution.contract import (
    CUDAFreezeProfile,
)

if TYPE_CHECKING:
    import torch

    from deepmd.export.snapshot import (
        PreparedModel,
    )

log = logging.getLogger(__name__)


def prepare_cuda_freeze(model: torch.nn.Module) -> CUDAFreezeProfile:
    """Prepare distinct descriptor leaves, independent of the enclosing model type.

    A leaf can implement ``prepare_cuda_freeze()`` to transform its private
    evaluation copy and return a profile. Other leaves contribute the
    conservative default, including in a hybrid with a tuned descriptor.
    """
    leaves = dict.fromkeys(
        leaf
        for module in model.modules()
        if (iter_leaves := getattr(module, "iter_leaf_descriptors", None)) is not None
        for leaf in iter_leaves()
    )
    profiles = [
        getattr(leaf, "prepare_cuda_freeze", CUDAFreezeProfile)() for leaf in leaves
    ]
    if not profiles:
        return CUDAFreezeProfile()
    return CUDAFreezeProfile(
        sample_atoms=max(p.sample_atoms for p in profiles),
        realize_opcount_threshold=min(p.realize_opcount_threshold for p in profiles),
        autotune_gemm=all(p.autotune_gemm for p in profiles),
    )


def compile_lower_package(
    program: torch.export.ExportedProgram,
    path: str,
    options: dict[str, Any],
    *,
    device: str,
) -> None:
    """Compile and check that the package records the requested device type."""
    import torch
    from torch._inductor import (
        aoti_compile_and_package,
        exc,
    )

    with torch.no_grad():
        try:
            aoti_compile_and_package(
                program, package_path=path, inductor_configs=options
            )
        except RuntimeError as error:
            # Inductor can wrap a code generation failure. Packaging and
            # allocation errors propagate without a second compilation.
            cause = (
                error.inner_exception if isinstance(error, exc.InductorError) else error
            )
            if not options.get("epilogue_fusion") or not isinstance(
                cause, (AssertionError, exc.CppCompileError, exc.CppWrapperCodegenError)
            ):
                raise
            log.warning("Retrying AOTI compilation without epilogue fusion: %s", error)
            aoti_compile_and_package(
                program,
                package_path=path,
                inductor_configs={**options, "epilogue_fusion": False},
            )

    # Native and Python loaders select one device for all programs in a
    # package. The compiler records the actual target after lowering.
    compiled = torch._C._aoti.AOTIModelPackageLoader.load_metadata_from_package(
        path, "model"
    )
    target = compiled["AOTI_DEVICE_KEY"]
    if target != device:
        raise RuntimeError(
            f"AOTInductor compiled {path!r} for {target}, but the exported "
            f"graph targets {device}."
        )


def compiler_options(model: PreparedModel) -> dict[str, Any]:
    """Return model-specific compiler options shared by all packaged programs."""
    from deepmd.execution.programs.compat import (
        configure_inductor,
    )

    options = configure_inductor(aoti=True)
    profile = model.cuda_profile
    if profile is not None:
        options["realize_opcount_threshold"] = profile.realize_opcount_threshold
        if profile.autotune_gemm:
            options.update(
                max_autotune_gemm=True,
                max_autotune_gemm_backends="ATEN,TRITON",
                epilogue_fusion=True,
            )
            options["aot_inductor.use_runtime_constant_folding"] = True
    return options


def lower_options(prepared: PreparedModel, options: dict[str, Any]) -> dict[str, Any]:
    """Specialize the primary program without changing the rebuild options."""
    lower = options.copy()
    snapshot = prepared.snapshot
    # DPA4 gathers the same node features across successive CPU blocks.
    # Graph builders validate the endpoints before these repeated gathers.
    if snapshot.dpa4 and snapshot.target_device.type == "cpu":
        lower["assert_indirect_indexing"] = False
    if snapshot.route is not None and snapshot.route.runtime_constant_folding:
        lower["aot_inductor.use_runtime_constant_folding"] = True
    # The Python tuning wrapper needs a complete, executable sample. It
    # cannot bind the half-mesh symbols of a PME grid or cache initialization
    # kernels generated separately by runtime constant folding.
    if (
        prepared.cuda_profile is not None
        and PME_MESH not in prepared.metadata.get("topologies", ())
        and not lower.get("aot_inductor.use_runtime_constant_folding")
    ):
        lower["triton.autotune_at_compile_time"] = False
    if (
        len(prepared.checkpoint_units) > 1
        and prepared.cuda_profile == CUDAFreezeProfile()
    ):
        # Keep the frame condition load and cast together. Materializing
        # the cast gives a column selection an artificial two-frame minimum.
        lower["realize_opcount_threshold"] = 2
    return lower
