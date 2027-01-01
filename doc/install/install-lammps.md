# Install LAMMPS with DeePMD-kit

Choose **plugin mode** to add DeePMD-kit to a shared LAMMPS build, or
**built-in mode** to compile the pair styles into LAMMPS. Use a single
mode per executable. The final check evaluates the
[water example](../getting-started/quick_start.rst) with `pair_style deepmd`.

## Use a wheel with the plugin

The plugin in the Python wheel targets the PyPI build of LAMMPS
22 July 2025 Update 2. Install the matching executable with the `lmp`
extra and keep both in the same environment.

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit[lmp]>=4,<5'
```

Continue to [loading the pair styles](#load-the-pair-styles) and the
[model check](#check-the-pair-style). For a different MPI configuration,
Kokkos or a wheel without the plugin, build from source.

## Prepare a source build

Start at the DeePMD-kit repository root. Set `deepmd_root` to the
[native SDK prefix](install-from-source.md#install-deepmd-kits-c-interface).
For plugin mode, an [installed C library](install-from-c-library.md)
also works. Match the compiler, MPI implementation and C++ ABI of the
LAMMPS executable. Both build modes need Python 3.13 or later to generate
the citation header. To select an interpreter, pass
`-DPython_EXECUTABLE=/path/to/python3.13` to CMake when configuring the
project that builds the pair styles.

Use LAMMPS 30 September 2026 Update 2 (`stable_30Sep2026_update2`).
Use C++17 for the host or C++20 with Kokkos. Build the plugin against
this same release, including the update number.

For existing sources, set `lammps_root` to the directory containing
`src/` and `cmake/`. Otherwise, download the tag specified by the
DeePMD-kit checkout into a fresh directory.

```bash
LAMMPS_VERSION=$( . tools/build/versions.env && printf '%s' "$LAMMPS_VERSION" )
export lammps_root="$PWD/build/lammps-$LAMMPS_VERSION"
git clone --depth 1 --branch "$LAMMPS_VERSION" \
    https://github.com/lammps/lammps.git "$lammps_root"
```

For a fresh build, choose the LAMMPS build directory below. For an
existing build, set `lammps_build` to the directory containing that
executable's `CMakeCache.txt`.

```bash
lammps_build="$lammps_root/build"
```

Choose any additional LAMMPS packages before configuring either build.

- For `deepspin`, `dpa4spin` or `dpa4spin/kk`, add `-DPKG_SPIN=ON`.
  Check that `lmp -h` lists `spin` under atom styles before running the
  [NiO examples](../third-party/lammps-command.md#pair-style-deepspin).
- For `fix ttm`, add `-DPKG_EXTRA-FIX=ON`.
- For GPU-resident simulations, follow the [Kokkos instructions](#kokkos-pair-styles).

## Install LAMMPS (plugin mode)

Use shared libraries and the `PLUGIN` package. For an existing LAMMPS
build, keep its original source tree and build directory. Otherwise
build LAMMPS as follows.

```bash
cmake -S "$lammps_root/cmake" -B "$lammps_build" \
    -DPKG_PLUGIN=ON -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_PREFIX="$HOME/lammps" -DCMAKE_INSTALL_LIBDIR=lib &&
cmake --build "$lammps_build" --parallel 4 &&
cmake --install "$lammps_build" &&
export PATH="$HOME/lammps/bin:$PATH"
```

Configure DeePMD-kit with the same LAMMPS sources and build directory.
Install the client to its own prefix so that the original SDK retains
its package configuration. For a host built with the old libstdc++ ABI,
run `export LMP_CXX11_ABI_0=1` before configuring this C API plugin.

Point `LAMMPS_DIR` at the build directory containing `CMakeCache.txt`
so the plugin can match the host's MPI, integer width and Kokkos settings.

```bash
export plugin_root="$HOME/deepmd-plugin"
cmake -S . -B build/plugin \
    -DDEEPMD_C_ROOT="$deepmd_root" \
    -DLAMMPS_SOURCE_ROOT="$lammps_root" \
    -DLAMMPS_DIR="$lammps_build" \
    -DCMAKE_INSTALL_PREFIX="$plugin_root" &&
cmake --build build/plugin --parallel 4 &&
cmake --install build/plugin --component sdk
```

## Install the built-in pair styles

Use a fresh LAMMPS source tree. From the DeePMD-kit repository root,
run the following before configuring LAMMPS. Keep this variable set for
subsequent builds.

```bash
export deepmd_source_dir="$PWD"
```

Add the following line once at the end of the LAMMPS
`cmake/CMakeLists.txt`. The build uses the SDK under `deepmd_root`.

```cmake
include("$ENV{deepmd_source_dir}/src/integrations/lammps/builtin.cmake")
```

```bash
cmake -S "$lammps_root/cmake" -B "$lammps_build" \
    -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_PREFIX="$HOME/lammps" -DCMAKE_PREFIX_PATH="$deepmd_root" &&
cmake --build "$lammps_build" --parallel 4 &&
cmake --install "$lammps_build" &&
export PATH="$HOME/lammps/bin:$PATH"
```

For a traditional Make build, stage the package from the SDK build
directory, then enable `EXTRA-FIX` before `USER-DEEPMD`.

```bash
cmake --build build/sdk --target lammps &&
cp -R build/sdk/USER-DEEPMD "$lammps_root/src/" &&
cd "$lammps_root/src" &&
make yes-extra-fix &&
make yes-user-deepmd &&
make mpi -j4
```

Use the resulting `lmp_mpi` executable for the model check.

## Kokkos pair styles

For CUDA, add `-DPKG_KOKKOS=ON`, `-DKokkos_ENABLE_CUDA=ON` and the
[Kokkos architecture option for your GPU](https://docs.lammps.org/Build_extras.html#kokkos)
when configuring LAMMPS. With bundled Kokkos, add `-DCMAKE_CXX_STANDARD=20`
and `-DCMAKE_CXX_COMPILER="$lammps_root/lib/kokkos/bin/nvcc_wrapper"` to
both the LAMMPS and plugin CMake commands.

For plugin mode, also add `-DDEEPMD_LAMMPS_KOKKOS=ON` and
`-DKokkos_DIR="$lammps_build/lib/kokkos"` to the DeePMD-kit
configure command when using the bundled Kokkos package. Point
`Kokkos_DIR` at the directory containing `KokkosConfig.cmake` if it is
located elsewhere.

Use a compatible full-neighborhood model frozen for CUDA to verify
`deepmd/kk` or `dpa4spin/kk`. See [LAMMPS commands](../third-party/lammps-command.md)
for the model and device requirements.

## MPI for runs on several GPUs

Use the same MPI installation for the SDK, LAMMPS, plugin and launcher.
Configure each build with `-DMPI_CXX_COMPILER=/path/to/mpicxx` if MPI
discovery selects the wrong installation. Assign one GPU per MPI rank.
With CUDA-aware MPI, Kokkos can exchange data directly from GPU buffers.
If MPI cannot accept device pointers, use `-pk kokkos gpu/aware off`
to stage communication through host memory. Check a single configuration
on one and several ranks before starting dynamics.

## Load the pair styles

Choose the method for your installation in each job.

- With a wheel that includes the plugin, use the `lmp` executable from
  the same Python environment. It discovers the packaged plugin.
- Built-in pair styles are available directly in the executable.
- For a source-built plugin, set `plugin_root` to your plugin installation
  prefix and enable automatic loading in the job's shell.

```bash
export LAMMPS_PLUGIN_PATH="$plugin_root/lib/deepmd_lmp"
```

To load the source-built plugin explicitly, omit `LAMMPS_PLUGIN_PATH`
and put a `plugin load` command at the start of the LAMMPS input.
On Linux, use the absolute path to `$plugin_root/lib/libdeepmd_lmp.so`.
For example, for a plugin installed under `/opt/deepmd-plugin`, use

```lammps
plugin load /opt/deepmd-plugin/lib/libdeepmd_lmp.so
```

## Check the pair style

Run the following command from the `water/` directory of the
[quick start](../getting-started/quick_start.rst) with the CPU model
`model.pt2` in that directory.

```bash
lmp -var tag cpu -log cpu.log -in deployment/lammps/in.lammps
```

Check that `PotEng` at step zero for 192 atoms in `cpu.log` agrees with the
[Python energy](../inference/python.md#predict-one-periodic-frame) in eV,
then follow [Check one water frame](../third-party/lammps-command.md#check-one-water-frame)
to verify all force components and the six global pressure-derived virial
components with `check_water.py`. The input uses
`units metal` and maps types 1 and 2 to O and H. It evaluates a single
configuration without advancing the atoms, so a warning about missing
integration fixes is expected.
See [installation problems](../troubleshooting/installation.md) if the
pair style or model runtime cannot be loaded.
