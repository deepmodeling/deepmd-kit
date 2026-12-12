# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor preparation and compiler policy for PT-expt AOTInductor exports."""

import logging
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import torch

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
        options: dict[str, Any] = {
            "realize_opcount_threshold": self.realize_opcount_threshold,
        }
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
    """Compile a lower, retrying failed epilogue code generation without fusion."""
    from torch._inductor import (
        aoti_compile_and_package,
    )

    try:
        aoti_compile_and_package(program, package_path=path, inductor_configs=options)
    except RuntimeError as error:
        if not options.get("epilogue_fusion"):
            raise
        from torch._inductor import (
            exc,
        )

        # Inductor wraps internal assertions on versions with InductorError.
        # Packaging errors, missing compilers and allocation failures propagate.
        wrapped = isinstance(error, getattr(exc, "InductorError", ()))
        cause = error.inner_exception if wrapped else error
        if not isinstance(
            cause, (AssertionError, exc.CppCompileError, exc.CppWrapperCodegenError)
        ):
            raise
        log.warning("Retrying AOTI compilation without GEMM epilogue fusion: %s", error)
        aoti_compile_and_package(
            program,
            package_path=path,
            inductor_configs={**options, "epilogue_fusion": False},
        )
