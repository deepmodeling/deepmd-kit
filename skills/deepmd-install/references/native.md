# Install the model runtime and simulator clients

Choose one installation for each process. A Python wheel can provide
training operators without a native model runtime, LAMMPS plugin or i-PI
client. A C or C++ application needs the SDK headers and libraries.
For simulation, prepare a `.pt2` model for the target device with
`dp skills read deepmd-freeze`.

## Check a Python distribution

The `lmp` extra installs the 22 July 2025 Update 2 LAMMPS application
matching the plugin in DeePMD-kit release wheels. Keep the wheel and
source installations separate. After installing `'deepmd-kit[lmp]>=4,<5'`,
check the entry point in the activated environment.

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
is needed.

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

The Linux x86-64 release archive runs CPU `.pt2` models in one process.
A `build variant: cuda` message describes the core library. For CUDA
or MPI inference, build the full SDK with the matching libraries.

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

Check both listings for missing libraries and for paths to other SDKs
or PyTorch installations. A simulator can start successfully with a
different copy of LibTorch. On Linux, run the simulator with
`LD_DEBUG=libs` to check which libraries it loads.

For an MPI build, include the matching MPI library directory in
`LD_LIBRARY_PATH`, for example `$VIRTUAL_ENV/lib` for the MPICH wheel.
Keep that directory on the search path for Python jobs that use the
same MPI-enabled operators.

An SDK normally finds the runtime beside its libraries. If supplied
separately, set `DP_BACKEND_PLUGIN_PATH` to the directory containing
`libdeepmd_runtime.so` from the same build. Keep its `libdeepmd_op_pt.so`
available. This path selects the model runtime. LAMMPS discovers its own
pair style plugin separately.

## Build a full SDK if needed

Start at the root of the unpacked DeePMD-kit source distribution with
CMake 3.25.2 or newer, C and C++ compilers and PyTorch with the
AOTInductor package loader. Check the compiler requirements for your
PyTorch version in `dp skills read deepmd-install references/packages.md`.
Choose a fresh installation prefix.

```bash
export deepmd_root="$PWD/sdk"
cmake -S . -B build/sdk -DCMAKE_INSTALL_PREFIX="$deepmd_root" \
    -DUSE_PT_PYTHON_LIBS=ON &&
cmake --build build/sdk --parallel 4 &&
cmake --install build/sdk --component sdk &&
"$deepmd_root/bin/dp_ipi"
```

For standalone LibTorch replace `-DUSE_PT_PYTHON_LIBS=ON` with
`-DTorch_DIR="$libtorch_root/share/cmake/Torch"`, where `libtorch_root`
names its prefix. For native GPU kernels add `-DUSE_CUDA_TOOLKIT=ON` or
`-DUSE_ROCM_TOOLKIT=ON` with the matching toolkit.

For Python and the SDK in a single Linux process, set `PYTORCH_ROOT`
to the active torch package directory and `deepmd_root` to a fresh
prefix. The combined build below defaults to CPU operators. For GPU
operators, set `DP_VARIANT=cuda` or `DP_VARIANT=rocm` on the pip command
with the matching toolkit. Use a fresh build directory for each variant.

```bash
CMAKE_ARGS="-DBUILD_CPP_IF=ON -DDEEPMD_INSTALL_SDK=ON" \
    python -m pip install -Cbuild-dir=build/combined . &&
cmake --install build/combined --component sdk --prefix "$deepmd_root"
```

[Set the library search path](#use-an-existing-sdk) for the combined
build. Check that both clients load a single `libdeepmd_op_pt.so` in
the process. Use `dp skills read deepmd-simulation` to check a prediction
in the installed client. A successful link alone cannot check the model runtime,
which loads when the client opens a model.

## Add a plugin to an existing LAMMPS installation

Build LAMMPS from `stable_30Sep2026_update2` with shared libraries,
the PLUGIN package and C++17. For Kokkos use C++20 in both builds.
Enable SPIN for spin simulations and EXTRA-FIX for `fix ttm`.

Set `lammps_root` to the absolute source directory containing `src/`
and `lammps_build` to the matching CMake build directory containing
`CMakeCache.txt`. Match the host compiler, C++ ABI, integer sizes and
MPI configuration. If the host uses the old libstdc++ ABI, set
`export LMP_CXX11_ABI_0=1` before configuring the C API plugin.
Install the plugin from the unpacked DeePMD-kit source distribution.
Use a separate build directory for each installation prefix to keep
the uninstall manifests distinct.

```bash
export plugin_root="$PWD/plugin"
cmake -S . -B build/plugin -DDEEPMD_C_ROOT="$deepmd_root" \
    -DLAMMPS_SOURCE_ROOT="$lammps_root" -DLAMMPS_DIR="$lammps_build" \
    -DCMAKE_INSTALL_PREFIX="$plugin_root" &&
cmake --build build/plugin --parallel 4 &&
cmake --install build/plugin --component sdk
```

For an MPI host use the same MPI installation for the SDK, plugin,
LAMMPS and launcher. Select it at configure time with
`-DMPI_CXX_COMPILER="$(command -v mpicxx)"` if needed. For a Kokkos host
requesting device styles, add `-DDEEPMD_LAMMPS_KOKKOS=ON` and
`-DKokkos_DIR="$lammps_build/lib/kokkos"`, adjusting the latter to the
directory of the host's `KokkosConfig.cmake`. Match its execution space
and architecture. For `dpa4spin/kk` enable both SPIN and KOKKOS.

Enable autoload in each job. For a built-in style skip these commands
and look for `deepmd` under Pair styles in `lmp -h`.

```bash
export LAMMPS_PLUGIN_PATH="$plugin_root/lib/deepmd_lmp"
printf 'plugin list\n' | lmp -log none
```

Expect `pair style plugin deepmd`. For GPU and MPI setup and the
step-zero comparison, use `dp skills read lammps-deepmd`. For missing
symbols or conflicting MPI libraries, use
`dp skills read deepmd-install references/diagnostics.md`.
