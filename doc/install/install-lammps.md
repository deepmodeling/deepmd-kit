# Install LAMMPS with DeePMD-kit

Choose **plugin mode** to add DeePMD-kit to a shared LAMMPS build, or
**built-in mode** to compile the pair styles into LAMMPS. Use a single
mode per executable. The final check evaluates the
[water example](../getting-started/quick_start.rst) with `pair_style deepmd`.

## Use a wheel with the plugin

For a released wheel containing the plugin, install the matching LAMMPS
application through the `lmp` extra.

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit[lmp]>=4,<5'
```

Run the [model check](#check-the-pair-style) with the `lmp` executable in
that environment. If the wheel lacks the plugin, or if your installation
needs a particular MPI or Kokkos build, build from source.

## Prepare a source build

Start at the DeePMD-kit repository root. Set `deepmd_root` to the
[native SDK prefix](install-from-source.md#install-deepmd-kits-c-interface).
For plugin mode, an [installed C library](install-from-c-library.md)
also works. Use Python for the build and select the same compiler, MPI
and C++ ABI as the LAMMPS executable.

Set `lammps_root` to the directory containing the desired LAMMPS
`src` and `cmake` directories. To download the default source release
into a fresh directory, use the version supplied by the checkout.

```bash
export deepmd_source_dir="$PWD"
. tools/build/versions.env
export lammps_root="$PWD/build/lammps-$LAMMPS_VERSION"
git clone --depth 1 --branch "$LAMMPS_VERSION" \
    https://github.com/lammps/lammps.git "$lammps_root"
```

For `dpa4spin/kk`, choose a LAMMPS release dated 4 July 2026 or later
and use `-DCMAKE_CXX_STANDARD=20` for both LAMMPS and the plugin. This
version constraint applies only to the Kokkos native-spin style.

## Install LAMMPS (plugin mode)

Use LAMMPS dated 8 April 2021 or later with shared libraries and the
`PLUGIN` package. If you have a suitable build, keep its original source
tree and build directory. Otherwise build LAMMPS as follows.

```bash
cmake -S "$lammps_root/cmake" -B "$lammps_root/build" \
    -DPKG_PLUGIN=ON -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_PREFIX="$HOME/lammps" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$lammps_root/build" --parallel 4
cmake --install "$lammps_root/build"
export PATH="$HOME/lammps/bin:$PATH"
```

Configure DeePMD-kit with the same LAMMPS sources and build directory.
Install the client to its own prefix so that the original SDK retains
its package configuration.

```bash
export plugin_root="$HOME/deepmd-plugin"
cmake -S . -B build/plugin \
    -DDEEPMD_C_ROOT="$deepmd_root" \
    -DLAMMPS_SOURCE_ROOT="$lammps_root" \
    -DLAMMPS_DIR="$lammps_root/build" \
    -DCMAKE_INSTALL_PREFIX="$plugin_root"
cmake --build build/plugin --parallel 4
cmake --install build/plugin --component sdk
```

For LAMMPS dated 24 March 2022 or later, enable automatic plugin loading
in each job.

```bash
export LAMMPS_PLUGIN_PATH="$plugin_root/lib/deepmd_lmp"
```

For earlier versions, [load the plugin explicitly](../third-party/lammps-command.md)
using the full path to the library, `$plugin_root/lib/libdeepmd_lmp.so`
on Linux.

## Install the built-in pair styles

Use a fresh LAMMPS source tree. Add the following line once at the end of
its `cmake/CMakeLists.txt`. The build will use the SDK under `deepmd_root`.

```cmake
include("$ENV{deepmd_source_dir}/src/integrations/lammps/builtin.cmake")
```

Keep `deepmd_source_dir` exported during configuration and builds.

```bash
cmake -S "$lammps_root/cmake" -B "$lammps_root/build" \
    -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_PREFIX="$HOME/lammps" -DCMAKE_PREFIX_PATH="$deepmd_root"
cmake --build "$lammps_root/build" --parallel 4
cmake --install "$lammps_root/build"
export PATH="$HOME/lammps/bin:$PATH"
```

For releases using traditional Make, stage the package from the SDK build
directory, then enable `EXTRA-FIX` before `USER-DEEPMD`.

```bash
cmake --build build/sdk --target lammps
cp -R build/sdk/USER-DEEPMD "$lammps_root/src/"
cd "$lammps_root/src"
make yes-extra-fix
make yes-user-deepmd
make mpi -j4
```

Use the resulting `lmp_mpi` executable for the model check.

## Kokkos pair styles

For GPU-resident simulations, configure LAMMPS with `-DPKG_KOKKOS=ON`
and the [Kokkos options for your GPU](https://docs.lammps.org/Build_extras.html#kokkos).
For plugin mode, also add `-DDEEPMD_LAMMPS_KOKKOS=ON` and
`-DKokkos_DIR="$lammps_root/build/lib/kokkos"` to the DeePMD-kit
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

## Check the pair style

Run the following command from the `water/` directory of the
[quick start](../getting-started/quick_start.rst) with the CPU model
`model.pt2` in that directory.

```bash
lmp -in deployment/lammps/in.lammps
```

Check that `PotEng` at step zero for 192 atoms agrees with the
[Python energy](../inference/python.md) in eV. The input uses
`units metal` and maps types 1 and 2 to O and H. It evaluates a single
configuration without advancing the atoms, so a warning about missing
integration fixes is expected.
See [installation problems](../troubleshooting/installation.md) if the
pair style or model runtime cannot be loaded.
