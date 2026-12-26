<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->

# MUSA kernels for MTT S5000

With MUSA 4.3, CMake 3.25.2 or newer and GNU binutils, set `MUSA_HOME` to
the SDK root or put its `bin` directory on `PATH`. From the repository root, run

```sh
cmake -S source -B build-musa -DUSE_MUSA_TOOLKIT=ON -DBUILD_CPP_IF=OFF
cmake --build build-musa --target check_musa
```

This builds `deepmd_op_musa` from the shared coordinate, region, GELU, force
and virial sources, including their gradients. Link the target to use its
C++ entry points with device pointers. The check also compiles four device
probes and verifies their symbols in the unpacked `mp_31` image. No device
is needed. Framework dispatch, neighbor sorting, environment matrices and
tabulation are outside this target.

The target uses `mcc -fno-fast-math -fdenormal-fp-math=ieee` and leaves
MUSA flush-to-zero disabled. The CUDA option `--ftz=false` is specific to
`nvcc`. Configure each accelerator toolkit in a separate build directory.

The fitting tile uses 32 lanes and register operands for 16 by 8 WMMA.
The 32 by 32 SQMMA operation uses four warps, shared-memory descriptors
and an explicit wait. Both accumulate FP16 products in FP32. Device execution
is still required to validate numerical results and measure performance.
