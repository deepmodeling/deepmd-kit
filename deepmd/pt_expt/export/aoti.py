# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor preparation and compiler policy for PT-expt AOTInductor exports."""

from __future__ import (
    annotations,
)

import contextlib
import logging
import os
import platform
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.pt_expt.export.snapshot import (
        PreparedModel,
    )

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CUDAFreezeProfile:
    """CUDA graph trace size and compiler choices for one descriptor.

    Early realization protects attention force and virial derivatives. GEMM
    tuning is a separate opt-in: a wide edge stream may need both.
    """

    sample_atoms: int = 7
    realize_opcount_threshold: int = 0
    autotune_gemm: bool = False

    def inductor_options(self) -> dict[str, Any]:
        from torch._inductor import (
            config,
        )
        from torch.backends.cpu import (
            get_cpu_capability,
        )

        options: dict[str, Any] = {
            "realize_opcount_threshold": self.realize_opcount_threshold,
        }
        # A CUDA archive still loads a native host wrapper. Inductor can
        # select AVX-512 independently via -march=native and its CPU vector ISA.
        if (
            platform.machine().lower() in {"x86_64", "amd64"}
            and "TORCHINDUCTOR_CPP_MARCH" not in os.environ
            and getattr(config.cpp, "march", "") is None
            and get_cpu_capability() in {"AVX2", "AVX512"}
        ):
            options["cpp.march"] = "x86-64-v3"
            if config.cpp.simdlen is None:
                options["cpp.simdlen"] = 256
        if self.autotune_gemm:
            options.update(
                max_autotune_gemm=True,
                max_autotune_gemm_backends="ATEN,TRITON",
                epilogue_fusion=True,
            )
            options["aot_inductor.use_runtime_constant_folding"] = True
        return options


def prepare_cuda_freeze(model: torch.nn.Module, *, graph: bool) -> CUDAFreezeProfile:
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
        autotune_gemm=graph and all(p.autotune_gemm for p in profiles),
    )


def compile_lower_package(
    program: torch.export.ExportedProgram, path: str, options: dict[str, Any]
) -> None:
    """Compile a lower, retrying a known code generation failure once."""
    from torch._inductor import (
        aoti_compile_and_package,
    )

    from deepmd.pt_expt.execution.compat import (
        _torch_release,
        aoti_runtime_diagnostics,
    )

    with aoti_runtime_diagnostics():
        try:
            aoti_compile_and_package(
                program, package_path=path, inductor_configs=options
            )
        except RuntimeError as error:
            from torch._inductor import (
                exc,
            )

            # Inductor wraps internal assertions on versions with InductorError.
            # Packaging errors, missing compilers and allocation failures propagate.
            wrapped = isinstance(error, getattr(exc, "InductorError", ()))
            cause = error.inner_exception if wrapped else error
            if options.get("epilogue_fusion") and isinstance(
                cause, (AssertionError, exc.CppCompileError, exc.CppWrapperCodegenError)
            ):
                option = "epilogue_fusion"
            elif wrapped and _torch_release() == (2, 10):
                from torch._inductor import (
                    config,
                )
                from torch._inductor.codegen.simd import (
                    CantSplit,
                )

                # After fusion, merging the frame and atom loops can invalidate
                # the split chosen for a reduction over a dynamic atom count.
                option = "loop_ordering_after_fusion"
                if not isinstance(cause, CantSplit) or not options.get(
                    option, config.loop_ordering_after_fusion
                ):
                    raise
            else:
                raise
            log.warning("Retrying AOTI compilation with %s=False: %s", option, error)
            aoti_compile_and_package(
                program, package_path=path, inductor_configs={**options, option: False}
            )


@contextlib.contextmanager
def symbolic_shapes(*, aoti: bool = False) -> Iterator[None]:
    """Keep the deployment axes independent of the trace sample's layout.

    A local atom slice can become contiguous when no periodic images are
    needed. Layout checks must allow equal local and extended sizes as
    well as singleton frames and empty border plans.
    """
    from torch.fx.experimental import _config as symbolic_config

    from deepmd.pt_expt.execution.compat import (
        aoti_graph_layout_guards,
    )

    with (
        aoti_graph_layout_guards() if aoti else contextlib.nullcontext(),
        symbolic_config.patch(backed_size_oblivious=True),
    ):
        yield


def compiler_options(profile: CUDAFreezeProfile | None) -> dict[str, Any]:
    """Configure large-tensor indexing, stable reductions and CUDA code generation."""
    from deepmd.pt_expt.execution.compat import (
        build_inductor_compile_options,
        patch_aoti_int_array_cache,
        patch_inductor_force_int64_indexing,
        patch_inductor_reduction_reloads,
        patch_inductor_stable_sort_fallback,
    )

    # Force int64 tensor indexing so the flattened index of a large
    # data-dependent tensor never wraps past 2**31 into an illegal address,
    # synchronize cross-warp reduction reloads, and keep the compact edge
    # counts of per-block cutoffs unbounded.
    patch_aoti_int_array_cache()
    patch_inductor_force_int64_indexing()
    patch_inductor_reduction_reloads()
    patch_inductor_stable_sort_fallback()
    # Keep large node and edge extents on the CUDA x axis. In the CPU
    # gather loop indirect-index assertions can be hoisted above their
    # index declaration. The graph builders validate the endpoints.
    options = build_inductor_compile_options(inference=True)
    options["assert_indirect_indexing"] = False
    if profile is not None:
        options.update(profile.inductor_options())
    return options


def lower_options(
    prepared: PreparedModel, options: dict[str, Any], *, charge_state: bool
) -> dict[str, Any]:
    """Apply lowering choices that do not apply to an independent rebuild program."""
    from deepmd.pt_expt.execution.compat import (
        _torch_release,
    )

    snapshot = prepared.snapshot
    lower = dict(options)
    # PyTorch 2.10 CPU vectorization corrupts forces for compressed charge tables.
    if (
        snapshot.target_device.type == "cpu"
        and _torch_release() == (2, 10)
        and charge_state
    ):
        lower["cpp.simdlen"] = 1
    if snapshot.route is not None and snapshot.route.runtime_constant_folding:
        lower["aot_inductor.use_runtime_constant_folding"] = True
    if (
        len(prepared.checkpoint_units) > 1
        and prepared.cuda_profile == CUDAFreezeProfile()
    ):
        # Keep the frame condition load and cast together. Materializing
        # the cast gives a column selection an artificial two-frame minimum.
        lower["realize_opcount_threshold"] = 2
    return lower
