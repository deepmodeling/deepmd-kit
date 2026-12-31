# Build from source

Run the following commands in a POSIX shell at the root of a DeePMD-kit
checkout. Choose the build for the program that will open the model.

| Goal                                               | Build                                                | Result                                                   |
| -------------------------------------------------- | ---------------------------------------------------- | -------------------------------------------------------- |
| Train, fine-tune or export                         | [Python with PyTorch](#install-the-python-interface) | Python package, `dp` and native operators                |
| Read portable weights without compiling extensions | [NumPy reference](#numpy-reference)                  | Python package without compiled extensions               |
| Embed inference in a native application            | [C and C++ SDK](#install-deepmd-kits-c-interface)    | Headers, shared libraries, model runtime and i-PI client |
| Run Python and an SDK client together on Linux     | [Joint SDK](#use-python-and-the-sdk-in-one-process)  | Python and the SDK sharing one set of operators          |
| Add a simulator to an existing installation        | [External C library](install-from-c-library.md)      | Clients linked to the installed SDK                      |

## Install the Python interface

Use a [supported Python and PyTorch combination](easy-install.md).
The PyTorch extensions and LibTorch runtime require C++20 with MSVC or
PyTorch 2.14.x. Other compilers can use C++17 with PyTorch 2.13.x.
For CUDA builds, check that `nvcc` also supports the required standard.
This example starts in a fresh Python 3.13 environment.

```bash
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
```

For the default PyTorch release and CPU operators, run the following
command. If you need a particular PyTorch build or GPU operators, use
[the device-specific setup](#select-a-pytorch-build) first.

```bash
python -m pip install .
```

To develop against the checkout, use `python -m pip install -e .`.
Rebuild after changing native sources. Choose a fresh build directory
when changing toolchains, for example by passing
`-Cbuild-dir=build/python-cuda` to pip.

[Check the installation](easy-install.md#check-the-installation) from
outside the checkout, then run the
[water quick start](../getting-started/quick_start.rst).

### Select a PyTorch build

Install the [PyTorch build](https://pytorch.org/get-started/locally/)
for your platform and device. Check the installed version and point
the isolated build at the same package. The native extensions require
the matching PyTorch patch version at run time.

```bash
python -c 'import torch; print(torch.__version__)'
export PYTORCH_ROOT="$(python -c 'import torch; print(torch.__path__[0])')"
```

Run `python -m pip install .` for CPU operators or use the appropriate
GPU command below.

### CUDA requirements for PyTorch

Use CUDA 13 when supported by the target GPU, driver and PyTorch build.
Select a compatible CUDA 12 build for older GPUs. For example, a V100
requires support for `sm_70` in both PyTorch and the extensions. Set
`CUDAARCHS=70` before configuring a build for that GPU.

Select the toolkit that matches `torch.version.cuda`. Set `CUDA_HOME` to
its installation directory and check the compiler before building.

```bash
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDACXX" --version
python -c 'import torch; print(torch.version.cuda, torch.cuda.get_arch_list())'
DP_VARIANT=cuda python -m pip install .
```

For NVIDIA GPUs, `torch.version.cuda` must report the CUDA version of
the PyTorch build, and the selected CUDA toolkit must share the same
major version as PyTorch. A CPU-only package can accompany native CUDA
kernels, but it cannot execute CUDA tensor operators. On Linux, CUDA
PyTorch operator wheels resolve PyTorch's companion NVIDIA library
directories (`nvidia/cu13/lib` for CUDA 13, or
`nvidia/{cuda_runtime,cublas,cufft}/lib` for CUDA 12) relative to the
installed package rather than hardcoding a build-host toolkit path.
Keep the toolkit available to jobs that compile models for CUDA
deployment.

### ROCm

Select a ROCm build of PyTorch and set `ROCM_ROOT` to the matching toolkit
directory. Check the HIP version before installing. PyTorch uses
`cuda` device names for ROCm as well. See {envvar}`DEVICE` for GPU selection.

```bash
python -c 'import torch; print(torch.version.hip)'
DP_VARIANT=rocm python -m pip install .
```

### NumPy reference

The standard installation can read `.dp` files using NumPy. To build
DeePMD-kit on a machine without a C++ compiler, disable the native
extensions. This setting leaves the Python runtime dependencies,
including PyTorch, in place. For an exported model that calls DeePMD-kit
operators, use an installation that provides those operators.

```bash
DP_ENABLE_PYTORCH=0 python -m pip install .
python -I -c 'import deepmd.dpmodel; print(deepmd.dpmodel.__file__)'
```

To inspect a portable record, run the following in a directory containing
`model.dp`.

```python
from deepmd.dpmodel.serialization import load_dp_model

record = load_dp_model("model.dp")
print(record.keys())
```

Use the [model format guide](../troubleshooting/model-compatibility.md)
to choose a file for prediction or training.

## Install DeePMD-kit's C++ interface

All SDK builds require CMake 3.25.2 or later and C and C++ compilers.
Building the model runtime also requires LibTorch 2.13.x or 2.14.x with the
AOTInductor package loader header
`torch/csrc/inductor/aoti_package/model_package_loader.h`.
On Linux, use the C++ standard library ABI of that LibTorch build.

To build the C and C++ interfaces for a separate runtime, replace
`-DUSE_PT_PYTHON_LIBS=ON` below with `-DENABLE_PYTORCH=OFF`. Supply
the matching runtime and operator libraries when
[loading the model](../inference/cxx.md#model-runtime).

To use PyTorch from the active Python environment, configure the SDK in
its own build directory.

```bash
export deepmd_root="$HOME/deepmd"
cmake -S . -B build/sdk \
    -DCMAKE_INSTALL_PREFIX="$deepmd_root" \
    -DUSE_PT_PYTHON_LIBS=ON &&
cmake --build build/sdk --parallel 4 &&
cmake --install build/sdk --component sdk &&
"$deepmd_root/bin/dp_ipi"
```

The last command prints the i-PI client's usage. Look for headers under
`$deepmd_root/include/deepmd` and libraries under `$deepmd_root/lib`.
To check model loading and prediction, run a
[C or C++ example](../inference/cxx.md) with the water `model.pt2`.

Adjust the configure command for these installations.

- For standalone LibTorch, replace `-DUSE_PT_PYTHON_LIBS=ON` with
  `-DTorch_DIR=/path/to/libtorch/share/cmake/Torch`.
- For native device kernels, add `-DUSE_CUDA_TOOLKIT=ON` or
  `-DUSE_ROCM_TOOLKIT=ON`. Choose one toolkit per build directory.

### Use Python and the SDK in one process

On Linux, build both interfaces together. When the SDK loads a model,
it checks whether it can reuse an operator library already in the
process. Verify that both clients load a single copy. Prepare the
[Python environment and PyTorch build](#select-a-pytorch-build) and set
`PYTORCH_ROOT` to the installed PyTorch package. Choose an installation
prefix for the SDK, for example `export deepmd_root="$HOME/deepmd"`.

The command below builds CPU operators by default. For a GPU build,
set `DP_VARIANT=cuda` or `DP_VARIANT=rocm` on this pip command as well.
Use a fresh build directory when switching variants.

```bash
CMAKE_ARGS="-DBUILD_CPP_IF=ON -DDEEPMD_INSTALL_SDK=ON" \
    python -m pip install -Cbuild-dir=build/combined . &&
cmake --install build/combined --component sdk --prefix "$deepmd_root"
```

On Linux, the SDK prefix lies outside the Python wheel's library layout.
In each job, activate the build environment and add its PyTorch libraries
and any NVIDIA dependencies, including NCCL, to the search path.
Run the library lookup from the DeePMD-kit repository root. For MPI
builds, first include the matching MPI library directory in
`LD_LIBRARY_PATH`, for example `$VIRTUAL_ENV/lib` for the MPICH wheel.
An MPI-enabled wheel also needs that MPI runtime when Python loads
the operators, even for single-process jobs.

```bash
torch_dirs=$(python tools/build/torch_library_path.py)
export LD_LIBRARY_PATH="$deepmd_root/lib:$torch_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$deepmd_root/lib/libdeepmd_runtime.so" "$deepmd_root/lib/libdeepmd_op_pt.so"
```

Check both listings for missing libraries and paths to other SDKs.
When running both clients together, check the process's loaded libraries
for a single `libdeepmd_op_pt.so` from this build.

## Select build options

These settings apply when compiling from source. For settings read by
a running program see [Runtime environment variables](../env.md).

### Python build settings

| Environment variable            | Effect                                                                                               |
| ------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `DP_VARIANT`                    | Build `cpu` (default), `cuda` or `rocm` operators.                                                   |
| `DP_ENABLE_PYTORCH`             | Build PyTorch operators by default. Set to `0` to skip compilation of those operators.               |
| `PYTORCH_ROOT`                  | Select the installed `torch` package directory for compilation.                                      |
| `PYTORCH_VERSION`               | Select a supported PyTorch release if the build cannot find an installed package.                    |
| `CUDAToolkit_ROOT`, `ROCM_ROOT` | Locate a toolkit. ROCm also accepts `ROCM_PATH`.                                                     |
| `DP_ENABLE_IPI`                 | Set to `1` to include the [i-PI client](install-ipi.md).                                             |
| `DP_LAMMPS_VERSION`             | Set a LAMMPS Git tag to fetch its sources and build the [plugin](install-lammps.md).                 |
| `DP_ENABLE_LAMMPS_KOKKOS`       | Set to `1` with a LAMMPS tag or source tree and a matching Kokkos installation.                      |
| `DP_ENABLE_NATIVE_OPTIMIZATION` | Set to `1` to target the build machine's CPU. Avoid this for binaries distributed to different CPUs. |
| `CMAKE_ARGS`                    | Pass additional CMake arguments. Explicit `-D` definitions override the matching build settings.     |

### CMake options

Use `cmake -LAH -N build/sdk` to inspect the options for a configured SDK.
Pass the following definitions to `cmake -S .` or through `CMAKE_ARGS`
when building a Python package.

| Definition                             | When to use it                                                                               |
| -------------------------------------- | -------------------------------------------------------------------------------------------- |
| `-DLAMMPS_SOURCE_ROOT=...`             | Build a plugin against local sources. Alternatively set `LAMMPS_VERSION` to fetch a Git tag. |
| `-DDEEPMD_LAMMPS_KOKKOS=ON`            | Build Kokkos pair styles with the plugin.                                                    |
| `-DENABLE_NATIVE_OPTIMIZATION=ON`      | Target the host CPU for local use.                                                           |
| `-DDEEPMD_BYPASS_TORCH_CUDA_CHECK=OFF` | Require PyTorch's toolkit discovery even for a host build without a CUDA compiler.           |
| `-DDEEPMD_ENABLE_DPA4_FP64=ON`         | Include selected double-precision CUDA training kernels for numerical validation.            |
| `-DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON`   | Compile extra CUDA kernel shapes for custom DPA4C models beyond the preset shapes.           |

Additional kernel variants increase compile time and binary size.
