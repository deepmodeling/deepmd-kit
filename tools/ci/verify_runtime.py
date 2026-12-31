# SPDX-License-Identifier: LGPL-3.0-or-later
"""Identify the installed distribution, operator build and device seen by tests."""

import os
import subprocess
import sys
import tomllib
from importlib import (
    import_module,
    metadata,
)
from pathlib import (
    Path,
)

_VALID_DEVICES = frozenset({"cpu", "cuda", "rocm"})

_CPU_ONLY_OPS = ("deepmd::neighbor_search", "deepmd::neighbor_graph")

# Operators registered under CPU always and under CUDA for both CUDA and ROCm builds.
_SHARED_GPU_OPS = (
    "deepmd::tabulate_points",
    "deepmd_export::border_op",
)

# Operators registered under CPU always and under CUDA only for NVIDIA CUDA builds.
_CPU_AND_CUDA_OPS = (
    "deepmd::border_exchange",
    "deepmd::nv_matrix_to_canonical_into",
    "deepmd::dpa4c_graph_compress",
    "deepmd::graph_fitting",
    "deepmd::edge_force_virial",
    "deepmd::frame_scalar_sum",
)

# Operators registered under CUDA only when compiled against NVIDIA GPU PyTorch.
_CUDA_ONLY_OPS = (
    "deepmd::contact_record",
    "deepmd::contact_record.graph",
    "deepmd::dpa4c_canonical_compress_energy_force",
    "deepmd::dpa4c_canonical_compress_long_range_energy_force",
    "deepmd::dpa4_edge_radial",
    "deepmd::dpa4_edge_radial_backward",
    "deepmd::dpa4_grid_pair",
    "deepmd::dpa4_grid_pair_backward",
    "deepmd::dpa4_so2_conv",
    "deepmd::dpa4_so2_conv_backward",
    "deepmd::dpa4_wigner_dense",
    "deepmd::dpa4_wigner_dense_backward",
    "deepmd::dpa4_wigner_runs",
    "deepmd::dpa4_wigner_runs_backward",
    "deepmd::dpa4_zonal_scatter",
    "deepmd::dpa4_zonal_scatter_backward",
    "deepmd::latent_charge_sum",
    "deepmd::multipole_sum",
    "deepmd::ragged_nv_decode_matrix",
    "deepmd::ragged_nv_fill_native",
    "deepmd::ragged_nv_prep_and_count",
    "deepmd::ragged_nv_scan_num_neighbors",
    "deepmd::sezm_so2_value_fwd",
    "deepmd::verlet_displacements",
    "deepmd_train::assemble",
    "deepmd_train::dedup_keys",
    "deepmd_train::dedup_pairs",
    "deepmd_train::nodes",
    "deepmd_train::output_seed",
)


def _torch_device() -> str:
    """Identify the accelerator backend linked into the active PyTorch build."""
    import torch

    if torch.version.hip is not None:
        return "rocm"
    if torch.version.cuda is not None:
        return "cuda"
    return "cpu"


def _has_dispatch_kernel(qualified: str, dispatch_key: str) -> bool:
    """Return whether an operator has a dedicated kernel for the dispatch key."""
    import torch

    return torch._C._dispatch_has_kernel(
        qualified
    ) and torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key)


def _check_core_library(lib: Path, variant: str) -> None:
    """Verify that standalone GPU core libraries match ``DP_VARIANT``."""
    assert variant in _VALID_DEVICES, variant
    for backend in ("cuda", "rocm"):
        kernels = lib / f"libdeepmd_op_{backend}.so"
        assert kernels.is_file() is (variant == backend), (variant, kernels)


def _check_registrations(pt_device: str) -> None:
    """Check CPU, shared GPU and NVIDIA CUDA operator dispatch registrations."""
    assert pt_device in _VALID_DEVICES, pt_device
    for operator in (*_CPU_ONLY_OPS, *_SHARED_GPU_OPS, *_CPU_AND_CUDA_OPS):
        assert _has_dispatch_kernel(operator, "CPU"), operator
    for operator in _SHARED_GPU_OPS:
        assert _has_dispatch_kernel(operator, "CUDA") is (pt_device != "cpu"), (
            operator,
            pt_device,
        )
    for operator in (*_CPU_AND_CUDA_OPS, *_CUDA_ONLY_OPS):
        assert _has_dispatch_kernel(operator, "CUDA") is (pt_device == "cuda"), (
            operator,
            pt_device,
        )


def _check_sdk(lib: Path) -> None:
    """Verify the native SDK core libraries and PyTorch operator registrations."""
    import torch

    variant = os.environ["DP_VARIANT"]
    _check_core_library(lib, variant)
    # All standalone SDK jobs build against CPU PyTorch, including GPU cores.
    assert _torch_device() == "cpu", torch.__version__
    torch.ops.load_library(lib / "libdeepmd_op_pt.so")
    _check_registrations("cpu")
    sys.stdout.write(
        f"Native {variant} core, CPU tensor operators with Torch {torch.__version__}\n"
    )


def _check_neighbors(device: str) -> None:
    """Check that both CUDA search dependencies can run on the selected device."""
    from deepmd.execution.neighbor.nvalchemi.runtime import (
        require_nv_available,
    )
    from deepmd.execution.neighbor.vesin.search import (
        require_vesin_available,
    )

    require_nv_available(device, "CUDA test suite")
    require_vesin_available(device)


def _check_torch_version(version: str) -> None:
    """Check the installed release against the selected CI dependency group."""
    from packaging.requirements import (
        Requirement,
    )

    with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as f:
        (dependency,) = tomllib.load(f)["dependency-groups"]["pin_pytorch"]
    torch_pin = Requirement(dependency)
    assert version in torch_pin.specifier, (version, str(torch_pin))


def _check_wheel(mode: str) -> None:
    import torch

    import deepmd
    from deepmd.build_info import (
        GLOBAL_CONFIG,
    )
    from deepmd.execution.runtime import (
        cxx_op,
    )
    from deepmd.execution.runtime.device import (
        is_nvidia,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    assert mode in {"python", "shard", "native", "compile", "release"}, mode
    assert cxx_op.ENABLE_CUSTOMIZED_OP is (mode != "compile")
    wheel = metadata.distribution("deepmd-kit")
    package = Path(deepmd.__file__).resolve().parent
    assert package == Path(wheel.locate_file("deepmd")).resolve(), package
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert DEVICE.type == ("cpu" if mode == "release" else os.environ["DEVICE"]), DEVICE
    variant = os.environ["DP_VARIANT"]
    assert GLOBAL_CONFIG["dp_variant"] == variant, (
        GLOBAL_CONFIG["dp_variant"],
        variant,
    )
    sys.stdout.write(
        f"Python {sys.version}, DeePMD-kit {wheel.version} in {package}, "
        f"Torch {torch.__version__}, device {DEVICE}\n"
    )
    if DEVICE.type == "cuda":
        torch.ones(1, device=DEVICE).add_(1)
        torch.cuda.synchronize()
        if variant == "rocm":
            assert torch.version.hip is not None, torch.__version__
        else:
            assert is_nvidia(DEVICE), torch.__version__
            _check_neighbors(str(DEVICE))
        sys.stdout.write(f"{torch.cuda.get_device_properties(DEVICE)}\n")
    _check_torch_version(torch.__version__)
    if mode == "compile":
        return
    lib = package / "lib"
    _check_core_library(lib, variant)
    pt_device = GLOBAL_CONFIG["pt_device"]
    if mode == "release":
        assert pt_device == "cpu", pt_device
        if sys.platform == "linux":
            for name in ("libdeepmd_op_pt.so", "libdeepmd_runtime.so"):
                dynamic = subprocess.check_output(
                    ["readelf", "-d", lib / name], text=True
                )
                assert "$ORIGIN/../../torch/lib" in dynamic, (name, dynamic)
                assert "$ORIGIN/../../../.." not in dynamic, (name, dynamic)
        # The x86-64 manylinux wheel ships CUDA kernels alongside the CPU
        # operators. Verify the linked runtime without loading it on the host.
        if variant == "cuda":
            major = os.environ["CUDA_VERSION"].partition(".")[0]
            version = GLOBAL_CONFIG["cuda_version"]
            assert version.partition(".")[0] == major, (version, major)
            runtime = {"12": "cuda_runtime", "13": "cu13"}[major]
            location = f"$ORIGIN/../../nvidia/{runtime}/lib"
            for name in ("libdeepmd_op_cuda.so", "libdeepmd_dyn_cudart.so"):
                dynamic = subprocess.check_output(
                    ["readelf", "-d", lib / name], text=True
                )
                assert location in dynamic, (name, dynamic)
                if name == "libdeepmd_op_cuda.so":
                    assert f"[libcudart.so.{major}]" in dynamic, dynamic
    elif pt_device != "cpu" or DEVICE.type == "cuda":
        assert pt_device == variant == _torch_device() != "cpu", (
            pt_device,
            variant,
            torch.__version__,
        )
    _check_registrations(pt_device)
    sys.stdout.write(f"Verified {variant} core, {pt_device.upper()} tensor operators\n")
    if sys.platform != "linux":
        return
    loaded = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/libdeepmd_op_pt.so")
    }
    assert loaded == {(lib / "libdeepmd_op_pt.so").resolve()}, loaded
    if pt_device == "cuda" and is_nvidia(DEVICE):
        from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
            so2_conv_train,
        )
        from deepmd.execution.kernels.dpa4c import (
            graph_compress,
        )

        extended = mode in {"python", "shard"}
        if extended:
            import_module("nvalchemi")
        assert so2_conv_train.float64_available() is extended
        assert graph_compress.all_shapes_available() is extended


if __name__ == "__main__":
    if sys.argv[1] == "sdk":
        _check_sdk(Path(sys.argv[2]))
    else:
        _check_wheel(sys.argv[1])
