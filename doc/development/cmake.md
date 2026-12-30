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

With CMake, Ninja and a C++ toolchain, build the CPU algorithm tests in a
separate directory. CMake looks for GoogleTest and can fetch it when
missing. For an offline build, point `GTest_DIR` at the directory containing
`GTestConfig.cmake` if it is outside the normal search path.

```bash
build=$(mktemp -d)
cmake -S . -B "$build" -G Ninja -DBUILD_TESTING=ON \
    -DCMAKE_BUILD_TYPE=Debug -DENABLE_PYTORCH=OFF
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
under `$build/tests/models` by default. To prepare just the SE-A model
for a debugger, build the `deepmd_test_model_sea` target. Use a separate
fixture directory for each incompatible build.

For a GPU operator, check the selected toolkit, the linked PyTorch build
and the actual device of the test tensors. A CPU build of PyTorch can
accompany a GPU build of the core library. PyTorch also uses the `cuda`
device type for ROCm. Verify that the intended kernel ran and compare its
outputs and required derivatives with the reference implementation.

## Check DPA4 kernel launch settings

On an NVIDIA GPU with the matching PyTorch build, run the command for
the installed kernel library from the checkout root. These small edge
counts check one kernel family in cuTile or Triton.

```bash
python tools/kernels/sweep_cutile_dpa4.py --lmax 1 --cf 32 --kernels force_assembly --edges 16384
python tools/kernels/sweep_triton_dpa4.py --lmax 1 --cf 32 --kernels point_train --edges 2048
```

Each command prints a table entry for the selected GPU. To regenerate
an entry, choose the angular degree (`--lmax`) and width per focus
(`--cf`) of the target workload and omit `--edges` for the full sweep
size. The scripts name the corresponding launch table in their module
documentation. Verify the selected kernel on a full training or inference
step with matching inputs, precision and outputs before comparing times.

## Verify an installed SDK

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
