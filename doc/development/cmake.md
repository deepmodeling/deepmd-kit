# Build and test a native change

Configure DeePMD-kit from the repository root. Choose the smallest target
that exercises the change. Code under `src/cpp/ops/core/` can run independently
of PyTorch. Testing model execution also requires the operators under
`src/cpp/ops/torch/` and the loader in `src/cpp/runtime/`.

Each operator family groups its device implementations together.
For example, `src/cpp/ops/core/tabulation/` contains CPU code in `cpu/` and
kernels shared by CUDA and HIP builds in `gpu/shared/`.
NVIDIA-specific code goes in `gpu/nv/`, as in `src/cpp/ops/torch/graph/`.
The same convention applies in `src/python/deepmd/execution/kernels/`.

## Run the algorithm tests

Use CMake 3.25.2 or later, Ninja and a C++ compiler. Configure the
CPU tests in a separate build directory. CMake looks for GoogleTest
and can fetch it when missing. For an offline build, point `GTest_DIR` at the directory containing
`GTestConfig.cmake` if it is outside the normal search path.

```bash
build=$(mktemp -d)
cmake -S . -B "$build" -G Ninja -DBUILD_TESTING=ON \
    -DCMAKE_BUILD_TYPE=Debug -DENABLE_PYTORCH=OFF -DDEEPMD_INSTALL_SDK=OFF
cmake --build "$build" --target runUnitTests_lib
ctest --test-dir "$build" -R '^runUnitTests_lib$' --no-tests=error --output-on-failure
```

The single CTest entry runs the GoogleTest cases in `tests/cpp/lib/`.
Use `ctest --test-dir "$build" -V` with the same filter to see individual
case results. After editing an operator, repeat the build and test commands
in the same directory.

## Test model execution

Prepare the [native SDK build dependencies](../install/install-from-source.md)
and the Python package from the same checkout. In a fresh build directory,
enable the runtime and tests. This example uses the PyTorch libraries from
the active Python environment.

```bash
build=$(mktemp -d)
cmake -S . -B "$build" -G Ninja -DBUILD_TESTING=ON \
    -DCMAKE_BUILD_TYPE=Debug -DUSE_PT_PYTHON_LIBS=ON
cmake --build "$build" --target runUnitTests_c runUnitTests_cc
ctest --test-dir "$build" -R '^runUnitTests_(c|cc)$' --no-tests=error --output-on-failure
```

The C and C++ suites live in `tests/cpp/api_c/` and `tests/cpp/api_cc/`.
CTest prepares their model fixtures from `tests/cases/deployment/`. They go
under `$build/tests/models` by default. LeakSanitizer builds use
`$build/tests/models-lsan`. To prepare just the SE-A model
for a debugger, build the `deepmd_test_model_sea` target. Use a separate
fixture directory for each incompatible build.

For a GPU operator, check the selected toolkit, the linked PyTorch build
and the actual device of the test tensors. CMake reports the resolved
operator backend (`DeePMD PyTorch operators: ...`) during configuration.
A CPU build of PyTorch can accompany a GPU build of the core library,
whereas mixing incompatible GPU toolchains (such as CUDA with ROCm
PyTorch, or a CUDA toolkit whose major version differs from a CUDA
PyTorch build) fails at configure time. PyTorch also uses the `cuda`
device type for ROCm. Verify that the intended kernel ran and compare its
outputs and required derivatives with the reference implementation.

### Add a CUDA training engine

The standalone training graph operators require CUDA-enabled PyTorch
and `DEEPMD_PT_CUDA`. To add a whole-model program, open `src/cpp/ops/torch/CMakeLists.txt`. After the
includes for `long_range/sources.cmake` and `train/sources.cmake`, use
`if(DEEPMD_PT_CUDA)` to guard the program sources and the call to
`deepmd_training_sources()` that adds the traversal engine to
`deepmd_op_pt`. Register the program's `Program::Builder` with
`register_model`.

In `src/python/deepmd/execution/programs/training.py`,
`resolve_training_engine` passes a `TrainingRequest` to the module
returned by the descriptor's `training_engine()`. Implement
`bind_training(task)` on that module. Pass the kernel module and the
request to `bind_training(engine, task)` in
`src/python/deepmd/execution/programs/gpu/nv/engine.py`. It selects a
native model or a native descriptor with a separate readout.
Return `None` for an unsupported request. `CUDATrainingEngine.accepts`
checks the actual batch layout before execution.

With `DP_CUDA_TRAIN=2`, trace the registered operator on an eligible
batch. Compare outputs and parameter gradients with level 0. Check that
an unsupported request still runs through the tensor program.

If the program needs multipole field derivatives, also call
`deepmd_multipole_training_sources()` in the same CUDA block. Inference
builds independently of these training sources. Build the operator
library with the consuming program, exercise the field interfaces it
uses, such as `prepare_field` and `NetworkReader`, and verify outputs and
parameter gradients against the reference calculation.

### Verify compact CUDA inference

Follow the descriptor's `canonical_engine()` through
`resolve_canonical_lower` in `src/python/deepmd/execution/contract.py`.
A `SELECTED` result with `engine=None` uses the generic `graph` evaluator.
For a specialized engine, check the fitting and readout modes. Trace the
dispatched operators for a fused case and a composed case from
`tests/python/export/test_long_range.py`.
Compare energies, forces and virials with the tensor implementation at
the same precision and with the same long-range summation method.

## Check DPA4 kernel launch settings

On an NVIDIA GPU with the matching PyTorch build, run the command for
the installed kernel library from the checkout root. These small edge
counts check one kernel family in cuTile or Triton.

```bash
python tools/kernels/sweep_cutile_dpa4.py --kernels force_assembly --edges 16384
python tools/kernels/sweep_triton_dpa4.py --lmax 1 --cf 32 --kernels point_train --edges 2048
```

Each command prints a table entry for the selected GPU. To regenerate
an entry, omit `--edges` for the full sweep size. For kernels that
depend on the angular degree and width per focus, specify `--lmax`
and `--cf` for the target workload. The scripts name the corresponding
launch table in their module documentation. Verify the selected kernel on a full training or inference
step with matching inputs, precision and outputs before comparing times.

## Build a LAMMPS host for integration tests

Run `bash tools/build/build_lammps.sh` from the repository root in a
development environment. The script builds a shared LAMMPS library with
the PLUGIN, SPIN and MOLECULE packages in `build/lammps/`, installs the
host under `build/install/` and runs the `install-python` target for the
active Python environment. Set `LAMMPS_SOURCE_ROOT` to an existing source
tree to skip the download. Pass additional CMake options as arguments
to the script. Follow the [plugin and Kokkos instructions](../install/install-lammps.md)
to build the matching DeePMD-kit integration.

## Verify an installed SDK

Configure the SDK with `-DBUILD_TESTING=ON` and install it. To reuse
that build on Linux, set `BUILD_TMP_DIR` to the build directory and
`INSTALL_PREFIX` to the SDK prefix. For example, from the repository root,
run

```bash
BUILD_TMP_DIR="$PWD/build/sdk" INSTALL_PREFIX="$deepmd_root" \
    bash tools/ci/test_cc_local.sh --installed
```

CTest gives libraries in the build tree priority. Run a separate client
against the installation to check which libraries an external host loads.

Install the [SDK](../install/install-from-source.md#install-deepmd-kits-c-interface)
into an empty prefix. Build the [water clients](../inference/cxx.md#build-and-run-the-examples)
outside the build tree. Their `find_package(DeePMD REQUIRED)` call should
resolve to the installed prefix. Check `DeePMD_DIR` in the client's
`CMakeCache.txt` and confirm that each executable loads its libraries
from that prefix.

For a relocation check, move the test installation, configure the
clients in a fresh build directory with the new prefix and repeat the
predictions. Compare all force components in input order, the energy
and the virial. A successful link checks the exported CMake targets.
Opening the model also exercises [runtime discovery](../inference/cxx.md#model-runtime).
When [Python and the SDK share a process](../install/install-from-source.md#use-python-and-the-sdk-in-one-process),
verify that both clients load operators from the same build.
