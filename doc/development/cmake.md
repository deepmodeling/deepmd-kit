# Build and test a native change

Configure from the repository root with CMake 3.25.2 or later and a
matching LibTorch installation. The `deepmd` target builds a single shared
library for Python operators and the native SDK. The
[C interface](/skills/deepmd-install/references/source.md#install-deepmd-kits-c-interface)
is the binary interface for external clients.

## Build a test tree

For CPU kernels, set `Torch_DIR` to the directory containing
`TorchConfig.cmake` from a CPU build of LibTorch. A PyTorch installation
can supply this directory. The following example uses the active
Python environment.

```bash
Torch_DIR=$(python -c 'import torch; print(torch.utils.cmake_prefix_path + "/Torch")')
cmake -S . -B build/native -G Ninja -DTorch_DIR="$Torch_DIR" \
    -DDEEPMD_NATIVE=cpu -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
bash tools/ci/testing/check_ctest.sh build/native
```

The script compares the registered CTest cases with the results of that
run. After changing one file, repeat the last two commands. Use a fresh
build directory when switching compilers, LibTorch installations or
devices.

For NVIDIA kernels, set `Torch_DIR` to the CUDA build of LibTorch and
select the matching CUDA Toolkit. The following example targets compute
capability 12.0. Choose an architecture supported by the toolkit and
the device on which you will run the tests.

```bash
cmake -S . -B build/nv -G Ninja -DTorch_DIR="$Torch_DIR" \
    -DDEEPMD_NATIVE=nv -DCMAKE_CUDA_ARCHITECTURES=120-real \
    -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/nv
```

On a host with a matching GPU, run
`bash tools/ci/testing/check_ctest.sh build/nv --cuda`. The source build also exercises
`runtime.replay` and `training.program` on the device. If the builder
has no GPU, install the SDK and run the checks on the target host.

## Verify an installed SDK

[Install the SDK](/skills/deepmd-install/references/source.md#install-deepmd-kits-c-interface)
from the same build directory. Move the whole prefix to a different
location and set `SDK` to its new absolute path. Set `LIBTORCH` to the
matching LibTorch installation. From the checkout root on Linux, build
the [external clients](/skills/deepmd-install/references/native.md) in a fresh
directory against `DeePMD::c`. For CPU, run

```bash
export LD_LIBRARY_PATH="$SDK/lib:$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S tests/cpp -B build/client -DCMAKE_PREFIX_PATH="$SDK"
cmake --build build/client
bash tools/ci/testing/check_ctest.sh build/client
```

For NVIDIA, make the CUDA Toolkit and runtime libraries available,
add `-DDEEPMD_NATIVE=nv` to the configure command and pass `--cuda`
to the test script. Check the library and LibTorch paths with
`ldd build/client/test_deviation`. Use the [water examples](/skills/deepmd-simulation/references/sdk.md#build-and-run-the-examples)
to compare the energy, forces and virial with the same source model.
In a [shared Python process](/skills/deepmd-install/references/source.md#use-python-and-the-sdk-in-one-process),
check both loading orders.

## Add or change an operator

Keep the shared formula and tensor contract under
`src/cpp/ops/<algorithm>/`. The pointwise spline in `tabulation/` is one
example. `spline.h` defines the intervals and derivatives, `points.h`
describes the buffers, and `ops.cc` validates the tensors. CPU code
lives in `device/cpu/tabulation/` and CUDA code in
`device/nv/tabulation/`. Add each source to the corresponding device's
`cmake/sources.cmake`. The PyTorch device name for NVIDIA kernels is `cuda`.

Give each operator one schema. Register it and the available kernels through
the libraries held by `registration/operators.cc`. Device-specific registrations
for NVIDIA run in `device/nv/registration/operators.cc`. Register during
`dp_initialize` so the caller's ABI, build ID and runtime can be checked
before the dispatcher is modified. Python bindings use
`deepmd.execution.runtime.native.load()` before registering shape and derivative rules.

Install the Python package with the native implementation from the same
checkout. Exercise both a supported input and a case outside the kernel's
range. Check the actual device, dispatch and skips. For example, these
tests cover spline values and slopes, graph indexing and force assembly.

```bash
python -m pytest -q -rs tests/python/execution/kernels/tabulation/test_tabulate_points.py \
    tests/python/execution/kernels/geometry/test_graph_assembly.py
```

Verify the derivative the caller needs. The spline backward pass computes
the gradient with respect to each input point. Its own backward pass
differentiates only with respect to the incoming gradient. An exact
coordinate Hessian therefore uses the differentiable tensor expression.

### Add a CUDA training engine

For a model that supplies a whole-program builder, add the builder to
`deepmd_torch` and call `deepmd_training_sources(deepmd_torch)` at the end of
`src/cpp/ops/device/nv/cmake/training.cmake`. Programs that consume multipole field
derivatives also call `deepmd_multipole_training_sources(deepmd_torch)`. Register the
builder with `deepmd::training::register_model(training, build)` in the
NVIDIA registration function.

Bind the engine only when it covers the requested outputs, parameter
gradients and batch layout. With `DP_CUDA_TRAIN=2`, trace an eligible batch
and compare outputs, weight gradients and one optimizer update against
level 0. On an unsupported batch, verify that the tensor implementation runs.
Level 1 selects individual operators and does not require a model program.

### Verify compact CUDA inference

Compare energies, forces and virials against the tensor computation at the
same precision, with identical neighbor selection and long-range summation.
Check the actual fitting and readout operations for fused and composed
cases. Include empty rows, partial tiles and a non-default CUDA stream.

## Check DPA4 kernel launch settings

On an NVIDIA GPU with matching PyTorch and kernel dependencies, exercise a
small workload before regenerating the full launch table.

```bash
python tools/kernels/sweep_cutile_dpa4.py --kernels force_assembly --edges 16384
python tools/kernels/sweep_triton_dpa4.py --lmax 1 --cf 32 --kernels point_train --edges 2048
```

Omit `--edges` for a full sweep. Set `--lmax` and `--cf` to the degree and
width per focus used by the workload. Measure full training or inference
steps with the same inputs, precision and requested observables. Report
warmup separately and include peak memory and timing variation.

## Build a LAMMPS host for integration tests

Follow the [external plugin and Kokkos instructions](/skills/deepmd-install/references/lammps.md)
to build against the installed SDK and the host's matching toolchain.
Verify the plugin in that LAMMPS executable with a small prediction and
compare forces in the host's atom order.
