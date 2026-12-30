# SPDX-License-Identifier: LGPL-3.0-or-later
"""Identify the installed distribution, operator build and device seen by tests."""

import os
import sys
from importlib import (
    import_module,
    metadata,
)
from pathlib import (
    Path,
)


def _check_registrations(*, gpu: bool) -> None:
    """Check the dispatch keys shared by the CUDA and HIP implementations."""
    import torch

    for operator in (
        torch.ops.deepmd.tabulate_fusion_se_r.default,
        torch.ops.deepmd_export.border_op.default,
    ):
        assert operator.has_kernel_for_dispatch_key("CPU"), operator
        assert operator.has_kernel_for_dispatch_key("CUDA") is gpu, operator


def _check_sdk(lib: Path) -> None:
    """The SDK matrix pairs native toolchains with a CPU build of PyTorch."""
    import torch

    variant = os.environ["DP_VARIANT"]
    if variant in {"cuda", "rocm"}:
        kernels = lib / f"libdeepmd_op_{variant}.so"
        assert kernels.is_file(), kernels
    assert torch.version.cuda is None and torch.version.hip is None, torch.__version__
    torch.ops.load_library(lib / "libdeepmd_op_pt.so")
    _check_registrations(gpu=False)
    sys.stdout.write(
        f"Native {variant}, CPU tensor operators with Torch {torch.__version__}\n"
    )


def _check_neighbors(device: str, *, shard: bool) -> None:
    """Exercise automatic inference search independently of compact graph kernels."""
    import torch

    from deepmd.execution.neighbor.nvalchemi.bounded import (
        NvNeighborList,
    )
    from deepmd.execution.neighbor.nvalchemi.runtime import (
        require_nv_available,
    )
    from deepmd.execution.neighbor.ranked import (
        AdaptiveNeighborList,
        build_ranked_graph,
        make_neighbor_list,
    )
    from deepmd.execution.neighbor.vesin.bounded import (
        VesinNeighborList,
    )
    from deepmd.execution.neighbor.vesin.search import (
        require_vesin_available,
    )

    require_nv_available(device, "CUDA test suite")
    require_vesin_available(torch.device(device))
    if shard:
        return

    # The batch is wide enough to exercise the external periodic cell list
    # even on builds with native compact graph support for smaller systems.
    width = 21
    axis = torch.arange(width, dtype=torch.float64, device=device)
    coords = torch.cartesian_prod(axis, axis, axis).repeat(2, 1, 1)
    cell = (torch.eye(3, dtype=coords.dtype, device=device) * width).repeat(2, 1, 1)
    types = torch.zeros(coords.shape[:2], dtype=torch.long, device=device)
    search = make_neighbor_list("auto", coords.device)
    assert isinstance(search, AdaptiveNeighborList), search
    for frames, expected in ((1, VesinNeighborList), (2, NvNeighborList)):
        active = search.resolve(coords[:frames], types[:frames])
        assert isinstance(active, expected), (frames, active)
        graph = build_ranked_graph(
            coords[:frames],
            types[:frames],
            cell[:frames],
            1.25,
            [8],
            neighbor_list=active,
            pair_excl=None,
            edge_dtype=coords.dtype,
            coord_dtype=coords.dtype,
            sort_neighbors=False,
        )
        # Each site of the simple cubic lattice has six images in this shell.
        assert graph.edge_vec.device == coords.device
        centers = graph.edge_index[1, graph.edge_mask]
        counts = torch.bincount(centers, minlength=frames * coords.shape[1])
        assert torch.all(counts == 6)
        sys.stdout.write(
            f"{frames} frame(s): {type(active).__name__} on {coords.device}\n"
        )


def _check_wheel(mode: str) -> None:
    import torch

    import deepmd
    from deepmd.execution.runtime import (
        cxx_op,
    )
    from deepmd.execution.runtime.device import (
        is_nvidia,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    wheel = metadata.distribution("deepmd-kit")
    package = Path(deepmd.__file__).resolve().parent
    assert package == Path(wheel.locate_file("deepmd")).resolve(), package
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert DEVICE.type == os.environ["DEVICE"], DEVICE
    sys.stdout.write(
        f"Python {sys.version}, DeePMD-kit {wheel.version} in {package}, "
        f"Torch {torch.__version__}, device {DEVICE}\n"
    )
    variant = os.environ["DP_VARIANT"]
    if DEVICE.type == "cuda":
        torch.ones(1, device=DEVICE).add_(1)
        torch.cuda.synchronize()
        if variant == "rocm":
            assert torch.version.hip is not None, torch.__version__
        else:
            assert is_nvidia(DEVICE), torch.__version__
            _check_neighbors(str(DEVICE), shard=mode == "shard")
        sys.stdout.write(f"{torch.cuda.get_device_properties(DEVICE)}\n")
    if mode == "compile":
        assert torch.__version__.startswith("2.11."), torch.__version__
        assert not cxx_op.ENABLE_CUSTOMIZED_OP
        return
    has_gpu = (variant == "cuda" and is_nvidia("cuda")) or (
        variant == "rocm" and torch.version.hip is not None
    )
    _check_registrations(gpu=has_gpu)
    loaded = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/libdeepmd_op_pt.so")
    }
    assert loaded == {(package / "lib/libdeepmd_op_pt.so").resolve()}, loaded
    if is_nvidia(DEVICE):
        from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
            so2_conv_train,
        )
        from deepmd.execution.kernels.dpa4c import (
            canonical,
            graph_compress,
        )

        extended = mode in {"python", "shard"}
        if extended:
            import_module("nvalchemi")
        assert so2_conv_train.op_available()
        assert canonical.op_available()
        assert graph_compress.op_available()
        assert so2_conv_train.float64_available() is extended
        assert graph_compress.all_shapes_available() is extended


if __name__ == "__main__":
    if sys.argv[1] == "sdk":
        _check_sdk(Path(sys.argv[2]))
    else:
        _check_wheel(sys.argv[1])
