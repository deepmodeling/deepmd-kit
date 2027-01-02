# Use an installed C or C++ SDK

Start with the SDK and matching LibTorch used for the build. For source
installation, see `references/source.md` or run
`dp skills read deepmd-install references/source.md`. Set `SDK` and
`LIBTORCH` to their absolute installation prefixes. Use a fresh client
build directory whenever either prefix changes.

## Supply the runtime

On Linux, make both libraries available to the linker in each job.

```sh
cat "$SDK/share/deepmd/native.json"
export LD_LIBRARY_PATH="$SDK/lib:$LIBTORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$SDK/lib/libdeepmd.so"
```

Look for all LibTorch libraries in the selected installation and check
that nothing is missing. For CUDA, also supply the matching NVIDIA
runtime libraries on the execution host. The SDK includes the public
headers, `libdeepmd`, CMake configuration, build record and license
files. Move the entire prefix together. It relies on external LibTorch
and requires no Python interpreter to run the example clients.

## Compile a client

Use the exported CMake target for both C99 and C++17 applications.
For example, place this `CMakeLists.txt` beside your `main.c` using
`<deepmd/c_api.h>`.

```cmake
cmake_minimum_required(VERSION 3.25.2)
project(water LANGUAGES C)
find_package(DeePMD CONFIG REQUIRED)
add_executable(water main.c)
target_link_libraries(water PRIVATE DeePMD::c)
```

For C++, use `LANGUAGES CXX`, your C++ source file and
`<deepmd/deepmd.hpp>`. Both interfaces use the same C ABI.
`DeePMD::c` supplies the headers, ABI and expected library build
identity. Configure with `-DCMAKE_PREFIX_PATH="$SDK"` even after
relocating the SDK.

To test a complete example, use the copied `water/` directory and
a CPU `model.pt2` frozen from its DPA4C checkpoint. The first two
clients need a periodic whole-frame entry accepting double precision
coordinates and returning energy, forces and virial. Follow
`quickstart/README.md` for export. From `water/`, run

```sh
cmake -S deployment/native -B native-build -DCMAKE_PREFIX_PATH="$SDK" &&
cmake --build native-build &&
./native-build/infer_water_c model.pt2
```

With a C++17 compiler, also run

```sh
./native-build/infer_water_hpp model.pt2
```

Compare the total energy in eV, all nine force components in eV/Å and
all nine virial components in eV. Both clients use one H–O–H molecule
in a 10 Å cube. See `deployment/native/README.md` for the Python
comparison and the separate external neighbor list example.

## Install the i-PI socket client

Build `dp_ipi` separately in the DeePMD-kit source tree. Keep the SDK
and LibTorch available. Choose an empty installation prefix.

```sh
export CLIENT="$PWD/ipi-client"
cmake -S src/integrations/ipi -B build/ipi \
    -DCMAKE_PREFIX_PATH="$SDK" -DCMAKE_INSTALL_PREFIX="$CLIENT" &&
cmake --build build/ipi &&
cmake --install build/ipi
export PATH="$CLIENT/bin:$PATH"
dp_ipi
```

Expect a usage message requesting an input file. Install `ipi>=3.3.0`
in the Python environment that runs the server. Start the server first.
Follow `dp skills read deepmd-simulation references/ipi.md` or
`deployment/ipi/README.md` in the water example to check both processes
and the first potential energy.

For the external LAMMPS plugin use
`dp skills read deepmd-install references/lammps.md`.
