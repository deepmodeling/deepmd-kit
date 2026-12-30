# Install from source code

Start with a checkout of the version you intend to run. The commands
below use a POSIX shell and run from the repository root. Build the
Python package for training and the native SDK for C or C++ applications.
You can build them independently.

```bash
git clone https://github.com/deepmodeling/deepmd-kit.git
cd deepmd-kit
export deepmd_source_dir="$PWD"
```

## Install the Python interface

Use Python 3.10 or newer and a C++ compiler compatible with your PyTorch
build. The PyTorch models require `torch.library.triton_op` and
`torch.library.wrap_triton` even on the CPU. For eager training, choose
a release that provides both APIs. Compiled training supports PyTorch
2.11.x, 2.12.x and 2.13.x.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.11,<2.14'
export PYTORCH_ROOT="$(python -c 'import torch; print(torch.__path__[0])')"
```

To select a device-specific wheel, use the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).
Set `PYTORCH_ROOT` after installing the selected wheel so the isolated build
uses that same package.

The default build compiles CPU operators. For a CUDA or ROCm build, select
the corresponding variant below before installing.

```bash
python -m pip install '.[torch]'
```

Run `dp train -h` outside the checkout to check the installed command.
See [distributed training](../train/parallel-training.md) to run on multiple
devices.

### CUDA requirements for PyTorch

Prefer CUDA 13 when your GPU and driver support it. For a V100, use
CUDA 12 and ensure both PyTorch and the DeePMD-kit extensions include
`sm_70`. To target only the V100, set `CUDAARCHS=70` before configuring
a fresh build.

Compiling CUDA operators or generating CUDA code with Inductor requires
a toolkit matching `torch.version.cuda`. The PyTorch CUDA operators
require CUDA 11.8 or newer.

```bash
export CUDA_HOME=/path/to/cuda
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
python -c 'import torch; print(torch.version.cuda)'
python -c 'from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME)'
```

After checking the paths and versions, install with the CUDA variant.

```bash
DP_VARIANT=cuda python -m pip install '.[torch]'
```

Keep `CUDA_HOME` set in batch jobs or containers that compile code at run
time. For a ROCm build, select a matching ROCm PyTorch installation and
point `ROCM_ROOT` to the toolkit.

```bash
ROCM_ROOT=/path/to/rocm DP_VARIANT=rocm python -m pip install '.[torch]'
```

### NumPy reference

To work with portable `.dp` model records and the NumPy reference
implementation without installing PyTorch, use a separate environment.
Disable native extensions and install the base package from source.

```bash
DP_ENABLE_PYTORCH=0 python -m pip install .
python -I -c 'import deepmd.dpmodel'
```

Outside the source tree, read a portable model record directly.

```python
from deepmd.dpmodel.serialization import load_dp_model

record = load_dp_model("model.dp")
```

For training, checkpoint evaluation or export, use the PyTorch installation
above. See [model compatibility](../troubleshooting/model-compatability.md)
for the difference between a weight record and a restart checkpoint.

### Python build settings

:::{envvar} DP_VARIANT

Select `cpu` (default), `cuda` or `rocm` for the compiled operators.
:::

:::{envvar} CUDAToolkit_ROOT

Path to the CUDA toolkit. By default CMake searches for the toolkit.
:::

:::{envvar} ROCM_ROOT

Path to the ROCm toolkit. The installer also accepts `ROCM_PATH`.
:::

:::{envvar} DP_ENABLE_PYTORCH

Set to `1` (default) to build PyTorch operators. Set to `0` to skip
compiling them. Features that require custom operators need an installation
built with this option enabled.
:::

:::{envvar} PYTORCH_ROOT

Path to the installed `torch` package directory. When unset, the installer
searches the available Python package directories.
:::

:::{envvar} PYTORCH_VERSION

Select the build dependency when no installed PyTorch package is found.
An existing installation takes precedence.
:::

:::{envvar} DP_ENABLE_IPI

Set to `1` to build the i-PI driver with the Python package.
:::

:::{envvar} DP_LAMMPS_VERSION

Set to a LAMMPS Git tag to fetch its sources and build the matching
plugin. To use a local source tree, pass
`CMAKE_ARGS="-DLAMMPS_SOURCE_ROOT=/path/to/lammps"` when installing the
Python package.
:::

:::{envvar} DP_ENABLE_LAMMPS_KOKKOS

Set to `1` with {envvar}`DP_LAMMPS_VERSION` or
{cmake:variable}`LAMMPS_SOURCE_ROOT` to build the Kokkos plugin against a
matching Kokkos installation.
:::

:::{envvar} DP_ENABLE_NATIVE_OPTIMIZATION

**Choices**: `0`, `1`; **Default**: `0`

Enable compilation optimization for the native machine's CPU type. Do not enable it if generated code will run on different CPUs.
:::

:::{envvar} CMAKE_ARGS

**Type**: string

Additional CMake arguments. Explicit `-D` options override the corresponding
Python build settings. For example, `-DENABLE_PYTORCH=OFF` disables the
PyTorch operators even when {envvar}`DP_ENABLE_PYTORCH` is set to `1`.
:::

:::{envvar} <LANG>FLAGS

`<LANG>`=`CXX`, `CUDA` or `HIP`

**Type**: string

Default compilation flags to be used when compiling `<LANG>` files. See [CMake documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_FLAGS.html) for details.
:::

Other [CMake environment variables](https://cmake.org/cmake/help/latest/manual/cmake-env-variables.7.html) may also be critical.

## Install DeePMD-kit's C++ interface

Use CMake 3.25.2 or newer and a compiler compatible with LibTorch. The
native model runtime requires a LibTorch package containing the
`torch/csrc/inductor/aoti_package/model_package_loader.h` header.
Check that the compiler supports the required C++ standard and, on Linux,
that the C++ standard library ABI matches LibTorch.

To use PyTorch from the current Python environment, configure the standalone
SDK as follows.

```bash
export deepmd_root="$HOME/deepmd"
cmake -S source -B source/build \
    -DCMAKE_INSTALL_PREFIX="$deepmd_root" \
    -DUSE_PT_PYTHON_LIBS=ON
cmake --build source/build --parallel 4
cmake --install source/build
```

For a standalone LibTorch installation, replace `-DUSE_PT_PYTHON_LIBS=ON`
with `-DTorch_DIR=/path/to/libtorch/share/cmake/Torch`.
Add `-DUSE_CUDA_TOOLKIT=ON` to build CUDA kernels or
`-DUSE_ROCM_TOOLKIT=ON` to build HIP kernels. Configure only one toolkit
per build directory.

Headers go into `$deepmd_root/include` and libraries into `$deepmd_root/lib`.
See [linking a C or C++ application](../development/cmake.md),
[Install LAMMPS](install-lammps.md) and [Install i-PI](install-ipi.md).

### Use an external runtime

To build the C and C++ libraries without compiling the model runtime,
configure a separate build with `-DENABLE_PYTORCH=OFF`. When running a
model, supply matching `libdeepmd_runtime` and `libdeepmd_op_pt` libraries
from a full build. Follow the [runtime search order](../inference/cxx.md#model-runtime)
and make their LibTorch dependencies available to the dynamic linker.

To compile a client against an existing C library, use
[Install from a C library](install-from-c-library.md).

### CMake options

:::{cmake:variable} ENABLE_PYTORCH

Build PyTorch operators and the native model runtime. Defaults to `ON` for
a standalone SDK. Setting {cmake:variable}`DEEPMD_C_ROOT` selects an
installed C library and disables local runtime compilation.
:::

:::{cmake:variable} CMAKE_INSTALL_PREFIX

**Type**: `PATH`

Installation prefix for DeePMD-kit.
See also [CMake documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_INSTALL_PREFIX.html).
:::

:::{cmake:variable} USE_CUDA_TOOLKIT

**Type**: `BOOL` (`ON`/`OFF`), Default: `OFF`

Build GPU support with the CUDA toolkit.
:::

:::{cmake:variable} CUDAToolkit_ROOT

**Type**: `PATH`, **Default**: [Search automatically](https://cmake.org/cmake/help/latest/module/FindCUDAToolkit.html)

The path to the CUDA toolkit directory. PyTorch CUDA operators require NVCC 11.8 or newer.
See also [CMake documentation](https://cmake.org/cmake/help/latest/module/FindCUDAToolkit.html).
:::

:::{cmake:variable} USE_ROCM_TOOLKIT

**Type**: `BOOL` (`ON`/`OFF`), Default: `OFF`

Build GPU support with the ROCm toolkit.
:::

:::{cmake:variable} CMAKE_HIP_COMPILER_ROCM_ROOT

**Type**: `PATH`, **Default**: [Search automatically](https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html)

The path to the ROCm toolkit directory.
See also [ROCm documentation](https://rocm.docs.amd.com/en/latest/conceptual/cmake-packages.html).
:::

:::{cmake:variable} LAMMPS_SOURCE_ROOT

**Type**: `PATH`

Path to the local LAMMPS source tree for [plugin mode](./install-lammps.md#install-lammps-plugin-mode).
Alternatively, set `LAMMPS_VERSION` to a Git tag to fetch the sources.
If neither option is set, CMake skips building the plugin.
:::

:::{cmake:variable} USE_PT_PYTHON_LIBS

**Type**: `BOOL` (`ON`/`OFF`), Default: `OFF`

Locate LibTorch through the PyTorch package in the selected Python environment.
:::

:::{cmake:variable} DEEPMD_BYPASS_TORCH_CUDA_CHECK

**Type**: `BOOL` (`ON`/`OFF`), Default: `ON`

If `ON`, bypass PyTorch's CUDA toolkit discovery when CMake cannot find CUDAToolkit/`nvcc` and DeePMD-kit is not building CUDA support.
This helps CPU-only PyTorch builds use CUDA-enabled PyTorch wheels without requiring a local CUDA compiler.
:::

:::{cmake:variable} DEEPMD_ENABLE_DPA4_FP64

**Type**: `BOOL` (`ON`/`OFF`), Default: `OFF`

Compile float64 variants of selected DPA4 CUDA training kernels for numerical consistency tests.
This increases build time.
When installing with `pip`, pass the option through {envvar}`CMAKE_ARGS`, for example `CMAKE_ARGS="-DDEEPMD_ENABLE_DPA4_FP64=ON"`.
:::

:::{cmake:variable} DEEPMD_ENABLE_DPA4_ALL_SHAPES

**Type**: `BOOL` (`ON`/`OFF`), Default: `OFF`

Enable extended CUDA kernel shapes for custom DPA4C models.
The default build covers all official DPA4C presets.
Enabling additional shapes increases build time and library size.
When installing with `pip`, pass the option through {envvar}`CMAKE_ARGS`, for example `CMAKE_ARGS="-DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON"`.
:::

:::{cmake:variable} ENABLE_NATIVE_OPTIMIZATION

**Type**: `BOOL` (`ON`/`OFF`), Default: `OFF`

Enable compilation optimization for the native machine's CPU type.
Do not enable it if generated code will run on different CPUs.
:::

<!-- prettier-ignore -->

:::{cmake:variable} CMAKE_<LANG>_FLAGS

(`<LANG>`=`CXX`, `CUDA` or `HIP`)

**Type**: `STRING`

Default compilation flags to be used when compiling `<LANG>` files.
See also [CMake documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_FLAGS.html).
:::
