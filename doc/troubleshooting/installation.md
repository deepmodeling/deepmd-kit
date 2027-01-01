# Diagnose installation problems

## The command and Python import disagree

Activate the intended environment. Run these checks outside any checkout
and compare the executable and package paths.

```bash
command -v dp
python --version
dp --version
python -c 'import sys, deepmd; print(sys.executable, deepmd.__file__)'
python -m pip show deepmd-kit torch
python -m pip check
```

Check the [Python and PyTorch requirements](../install/easy-install.md). An editable installation
points to the checkout. A wheel should load from
the selected environment. If the locations differ, check the order of
`PATH` and remove any unrelated checkout from `PYTHONPATH` in that shell.
Use [the water example](../getting-started/quick_start.rst) to test the
model after correcting the environment.

## A compiler or operator reports incompatible libraries

Check the PyTorch installation used at run time.

```bash
python -c 'import torch; print(torch.__version__, torch.__file__, torch.compiled_with_cxx11_abi())'
```

Compare the PyTorch patch version and C++ ABI with the build log.
For undefined symbols, also check whether another SDK is first on the
dynamic library search path. Use a matching wheel, or rebuild against
the active PyTorch package with [`PYTORCH_ROOT`](../install/install-from-source.md#install-the-python-interface).
For a standalone SDK, check `Torch_DIR` and the compiler in the CMake
configure output. Use a fresh build directory after changing the
compiler, PyTorch or GPU toolkit.

On macOS, if CPU export reports a missing `omp.h` or `libomp`, check
that the compiler can find the OpenMP headers and runtime. The macOS
wheel tests use Homebrew's `libomp`.

## A frozen model reports a missing operator schema

An error such as `Could not find schema for deepmd::frame_scalar_sum`
means the process has no registration for an operator the model calls.
A build with `DP_ENABLE_PYTORCH=0` can read portable records but lacks
those operators. Use a wheel with the required native extensions or
[build them from source](../install/install-from-source.md#install-the-python-interface).
Restart the process and test the same model on one frame.

## PyTorch sees no GPU or export cannot find CUDA headers

Check on the compute node, inside the job's environment.

```bash
python -c 'import torch; print(torch.version.cuda, torch.version.hip, torch.cuda.device_count())'
```

The first two values identify CUDA and HIP support in the PyTorch build.
For NVIDIA GPUs check the CUDA version. For AMD GPUs check the HIP
version. If the expected version is present but the device count is zero,
check the driver and the job's visible devices. Check {envvar}`DEVICE`
against that count. For example, a job with one visible GPU can select
`cuda:0` even if the physical GPU has a different index.

If PyTorch sees the GPU but compilation fails, check that the
[CUDA toolkit](../install/install-from-source.md#cuda-requirements-for-pytorch)
matches PyTorch and that the compiler can find `cuda.h`. Some conda
installations place headers under `$CONDA_PREFIX/targets`. On Linux
x86-64, if `cuda.h` is in that target's include directory, expose it in
the build shell.

```bash
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
```

## LAMMPS cannot find the pair style

Run `command -v lmp` in the job environment and confirm how that
executable was installed. Follow the [loading instructions](../install/install-lammps.md#load-the-pair-styles)
for a wheel, a source-built plugin or a built-in style.

For a source-built plugin, verify that LAMMPS has the `PLUGIN` package.
If using automatic loading, check for `dpplugin.so` in the directory
listed in `LAMMPS_PLUGIN_PATH`. Explicit loading by full path can
reveal missing dependencies. Rebuild the plugin against the actual
LAMMPS sources, MPI and Kokkos configuration after changing the simulator.

For a traditional Make build, disable the existing package with
`make no-user-deepmd` in the LAMMPS `src` directory before replacing
`USER-DEEPMD`. Rebuild and run the [pair style check](../install/install-lammps.md#check-the-pair-style).

## The pair style loads but the model fails

Check the [model format](model-compatibility.md), target device and
[native runtime](../inference/cxx.md#model-runtime). If the runtime is
installed separately, point {envvar}`DP_BACKEND_PLUGIN_PATH` to its
directory. Make its matching operator library and LibTorch dependencies
available to the dynamic linker. Test the same compiled package on the
same frame in Python before starting a simulation.
