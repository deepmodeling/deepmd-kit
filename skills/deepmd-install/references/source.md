# Build from source

Start at the root of an unpacked DeePMD-kit source distribution or
checkout. Use a POSIX shell, a writable build directory and a fresh
installation prefix. Choose the build for the application that will run
the model. A standalone SDK build can skip the Python installation.

## Install the Python interface

Activate a fresh Python 3.13 or later environment. The default build
produces a pure Python wheel with PyTorch and dpdata as dependencies.
It skips the project's CMake build.

```sh
python -m pip install .
```

For Python development, use `python -m pip install -e .` instead. Changes
to Python source take effect on the next import in a new process.
Refresh the installation after changing dependencies, commands, example
files, guides or compiled code. Run the check in
`dp skills read deepmd-install` outside the checkout.

## Select a PyTorch build

For native extensions, install the intended
[PyTorch build](https://pytorch.org/get-started/locally/) first.
Check its version and CUDA support. A CPU build requires CPU PyTorch
even on a machine where CUDA PyTorch can run CPU operations.
The NVIDIA build requires CUDA PyTorch.

```sh
python -c 'import torch; print(torch.__file__, torch.__version__, torch.version.cuda)'
python -m pip install 'scikit-build-core>=1.0.3' 'packaging>=26.3' 'PyYAML>=6.0.3'
cmake --version
```

Use CMake 3.25.2 or newer and a C++17 compiler. Targets compiling
PyTorch 2.14 headers or using MSVC with PyTorch require C++20.
Match the C++ standard library ABI of LibTorch. On Linux,
`torch.compiled_with_cxx11_abi()` reports the PyTorch setting.

The following command builds CPU extensions in the active environment.
Disabling build isolation lets the build use that exact PyTorch
installation. Keep local wheel caches and build directories separate
for different toolchains, devices and PyTorch builds. Locally compiled
wheels can share a version number.

```sh
python -m pip install --no-build-isolation --no-cache-dir \
    -Cdeepmd.native=cpu -Cbuild-dir=build/python-cpu .
```

## CUDA requirements for PyTorch

Select a CUDA Toolkit version 12 or later matching the CUDA version
reported by PyTorch. Use one toolkit for NVCC, CCCL, CUDA runtime,
NVRTC, cuBLAS, cuBLASLt and cuFFT development files. Set `CUDA_HOME`
to its absolute root. Verify the target GPU architecture in both
PyTorch and the compiler before building. Use a fresh directory when
changing architectures or toolkits.

```sh
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
"$CUDACXX" --version
python -c 'import torch; print(torch.version.cuda, torch.cuda.get_arch_list())'
```

For Python extensions with CUDA PyTorch and the build requirements above,
run

```sh
python -m pip install --no-build-isolation --no-cache-dir \
    -Cdeepmd.native=nv -Cbuild-dir=build/python-nv .
```

Check the installed build and an actual calculation with
`dp skills read deepmd-install references/diagnostics.md`. A local build
with a different toolkit minor version needs its own verification.
For the exact release pairs, see
`dp skills read deepmd-install references/packages.md`.

## Install DeePMD-kit's C++ interface

For an independent CPU SDK, use a CPU LibTorch 2.13.x or 2.14.x
installation with the AOTInductor package loader headers. Set
`LIBTORCH` to its absolute root. The SDK uses the same CMake and
compiler requirements as the native extensions. It can build without
Python, MPI or a CUDA toolkit.

To use LibTorch from an active Python environment instead, set
`LIBTORCH` with the following command.

```sh
export LIBTORCH="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent)')"
```

In either case, verify that `Torch_DIR` contains `TorchConfig.cmake`.
Use a fresh absolute path for `SDK`. From the source root run

```sh
export Torch_DIR="$LIBTORCH/share/cmake/Torch"
export SDK="$HOME/deepmd-sdk"
cmake -S . -B build/cpu -DDEEPMD_NATIVE=cpu \
    -DTorch_DIR="$Torch_DIR" -DCMAKE_BUILD_TYPE=Release &&
cmake --build build/cpu --target deepmd &&
cmake --install build/cpu --component sdk --prefix "$SDK"
```

For a CUDA SDK, choose CUDA LibTorch and the matching toolkit as above.
Use `-DDEEPMD_NATIVE=nv` and change all three build directory arguments
to `build/nv`. Specify `-DCMAKE_CUDA_ARCHITECTURES` for the deployment
GPUs if the build host differs from the target.

Expect public headers under `include/deepmd/`, the library under `lib/`
and the build record at `share/deepmd/native.json`. Keep the matching
LibTorch installation available at run time. Follow
`references/native.md` or `dp skills read deepmd-install references/native.md`
to link and run an external client.

## Use Python and the SDK in one process

Build the Python extensions first, retaining the build directory as
shown above. Install the SDK from the same linked library. For the CPU
example, choose a new prefix and run

```sh
export SDK="$HOME/deepmd-sdk-python"
cmake --install build/python-cpu --component sdk --prefix "$SDK"
```

For NVIDIA, use `build/python-nv`. Check that the Python and SDK
`native.json` files agree on the build ID, ABI and PyTorch build.
Build the client against this SDK and confirm a single loaded
`libdeepmd` in the process. Rebuild dependent clients if the library
identity changes.
