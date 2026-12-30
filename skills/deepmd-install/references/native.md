# Install the model runtime and simulator clients

Choose one installation for each process. A Python wheel can provide
training operators without a native model runtime, LAMMPS plugin or i-PI
client. A C or C++ application needs the SDK headers and libraries.
For simulation, prepare a `.pt2` model for the target device with
`dp skills read deepmd-freeze`.

## Check a Python distribution

For LAMMPS, use a release wheel containing the plugin and install the
matching application with `'deepmd-kit[lmp]>=4,<5'`. In the activated
environment check what the wheel advertises to the LAMMPS launcher.

```bash
python - <<'PY'
from importlib.metadata import distribution

for entry in distribution("deepmd-kit").entry_points:
    if entry.group == "lammps.plugins":
        print(entry.name, entry.load()() or "no bundled plugin")
PY
command -v lmp
```

A plugin build should report the wheel's library directory. On Linux look
for `libdeepmd_lmpplugin.so` there. An empty result or `no bundled plugin`
means that a separate plugin or a LAMMPS build with the styles included
is needed. The `lmp` extra installs the application. It cannot add a
missing plugin to a wheel.

For i-PI, the `ipi` extra installs the server. Check `command -v dp_ipi`
and run `dp_ipi` to see the client usage with an input filename. If the
driver is absent, use the SDK client or build the Python package with
`DP_ENABLE_IPI=1 python -m pip install '.[ipi]'` from the unpacked source
distribution. See `dp skills read deepmd-simulation` for a socket test.

## Use an existing SDK

Set `deepmd_root` to the absolute installation prefix. For a supplied
Linux C library archive, extract it in an empty directory.

```bash
tar xzf libdeepmd_c.tar.gz
export deepmd_root="$PWD/libdeepmd_c"
ls "$deepmd_root/include/deepmd/c_api.h"
```

Locate `libdeepmd_c` in `lib` or `lib64`. A full SDK also has
`include/deepmd/DeepPot.h` and `libdeepmd_cc`. Use the C API or
`deepmd/deepmd.hpp` with the C library. For inference, supply the
matching model runtime, operators, LibTorch and any required accelerator
libraries on the machine running the client.

On Linux, if the archive provides `download_libtorch.sh`, run it inside
the extracted prefix with network access and source the resulting
`libtorch_env.sh` in each job. Offline, provide the same LibTorch
release and device variant with its `lib` on the library search path.
For a matching PyTorch installation, including a combined Python and SDK
build, activate that environment in each Linux job. With a `lib` SDK layout,
include the NVIDIA libraries that ship separately from PyTorch, such as NCCL.

```bash
torch_dirs=$(python - <<'PY'
from pathlib import Path

import torch

root = Path(torch.__file__).resolve().parent
dirs = [root / "lib", *sorted(root.parent.glob("nvidia/*/lib"))]
print(":".join(map(str, dirs)))
PY
)
export LD_LIBRARY_PATH="$deepmd_root/lib:$torch_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$deepmd_root/lib/libdeepmd_runtime.so" "$deepmd_root/lib/libdeepmd_op_pt.so"
```

Check both listings for missing libraries and paths to other SDKs.
For an MPI build, include the matching MPI library directory in
`LD_LIBRARY_PATH`, for example `$VIRTUAL_ENV/lib` for the MPICH wheel.

An SDK normally finds the runtime beside its libraries. If supplied
separately, set `DP_BACKEND_PLUGIN_PATH` to the directory containing
`libdeepmd_runtime.so` from the same build. Keep its `libdeepmd_op_pt.so`
available. This path selects the model runtime. LAMMPS discovers its own
pair style plugin separately.

## Build a full SDK if needed

Start at the root of the unpacked DeePMD-kit source distribution with
CMake 3.25.2 or newer, C and C++ compilers and a PyTorch installation
with the AOTInductor package loader. Choose a fresh installation prefix.

```bash
export deepmd_root="$PWD/sdk"
cmake -S . -B build/sdk -DCMAKE_INSTALL_PREFIX="$deepmd_root" \
    -DUSE_PT_PYTHON_LIBS=ON
cmake --build build/sdk --parallel 4
cmake --install build/sdk --component sdk
"$deepmd_root/bin/dp_ipi"
```

For standalone LibTorch replace `-DUSE_PT_PYTHON_LIBS=ON` with
`-DTorch_DIR="$libtorch_root/share/cmake/Torch"`, where `libtorch_root`
names its prefix. For native GPU kernels add `-DUSE_CUDA_TOOLKIT=ON` or
`-DUSE_ROCM_TOOLKIT=ON` with the matching toolkit. If one process loads
both the Python package and the SDK, use a single build of the operators.
With `PYTORCH_ROOT` set to the active torch package directory and
`deepmd_root` set to a new prefix, use this combined build instead.

```bash
CMAKE_ARGS="-DBUILD_CPP_IF=ON -DDEEPMD_INSTALL_SDK=ON" \
    python -m pip install -Cbuild-dir=build/combined .
cmake --install build/combined --component sdk --prefix "$deepmd_root"
```

On Linux, [set the library search path](#use-an-existing-sdk) for the
combined build. Use `dp skills read deepmd-simulation` to check a prediction
in the installed client. A successful link alone cannot check the model runtime,
which loads when the client opens a model.

## Add a plugin to an existing LAMMPS installation

Use a shared LAMMPS build dated 8 April 2021 or later with the PLUGIN
package. Set `lammps_root` to the host source directory containing `src/`
and `lammps_build` to its CMake build directory. Use the host compiler,
C++ ABI, integer sizes and MPI configuration. From the unpacked
DeePMD-kit source distribution, install the plugin separately from the SDK.

```bash
export plugin_root="$PWD/plugin"
cmake -S . -B build/plugin -DDEEPMD_C_ROOT="$deepmd_root" \
    -DLAMMPS_SOURCE_ROOT="$lammps_root" -DLAMMPS_DIR="$lammps_build" \
    -DCMAKE_INSTALL_PREFIX="$plugin_root"
cmake --build build/plugin --parallel 4
cmake --install build/plugin --component sdk
```

For an MPI host use the same MPI installation for the SDK, plugin,
LAMMPS and launcher. Select it at configure time with
`-DMPI_CXX_COMPILER="$(command -v mpicxx)"` if needed. For a Kokkos host
requesting device styles, add `-DDEEPMD_LAMMPS_KOKKOS=ON` and
`-DKokkos_DIR="$lammps_build/lib/kokkos"`, adjusting the latter to the
directory of the host's `KokkosConfig.cmake`. Match its execution space
and architecture. The `dpa4spin/kk` style requires LAMMPS dated 4 July
2026 or later and C++20 in both builds.

For LAMMPS dated 24 March 2022 or later, use the SDK plugin directory in
each job. For a built-in style, skip this step and check `lmp -h`.

```bash
export LAMMPS_PLUGIN_PATH="$plugin_root/lib/deepmd_lmp"
printf 'plugin list\n' | lmp -log none
```

Expect the requested pair style in the list. For explicit plugin loading,
GPU and MPI setup and the step-zero comparison, use
`dp skills read lammps-deepmd`. For missing symbols or conflicting MPI
libraries, use `dp skills read deepmd-install references/diagnostics.md`.
