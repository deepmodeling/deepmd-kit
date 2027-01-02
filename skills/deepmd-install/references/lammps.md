# Build LAMMPS and the DeePMD-kit plugin

Use the LAMMPS sources and build directory for the executable that will
run your job. The plugin is a separate project built against that host
and the installed DeePMD-kit SDK. Build the SDK following
`dp skills read deepmd-install references/source.md`. For runtime libraries,
see `dp skills read deepmd-install references/native.md`. The commands below
use a POSIX shell on Linux, fresh build and installation directories
and absolute paths.

## Prepare a source build

A known pairing is LAMMPS 30 September 2026 Update 2 with Kokkos 5.2.1.
Check other releases against their actual interfaces and a calculation.
Set `LAMMPS_SOURCE_ROOT` to the LAMMPS checkout containing `src/` and
`cmake/`, and `LAMMPS_DIR` to its build directory. If LAMMPS already
exists, keep the original directories and skip the host build.

Use the same compiler and C++ ABI for the host and plugin. Decide between
MPI and serial execution before configuring either project. For MPI, use
the same headers, libraries and launcher. Set `-DBUILD_MPI=OFF` on the
host for a serial build. Add `-DPKG_SPIN=ON` for spin styles or
`-DPKG_EXTRA-FIX=ON` for `fix ttm`. Select Kokkos options before building
the host if device styles are needed.

```sh
export LAMMPS_DIR="$LAMMPS_SOURCE_ROOT/build"
export LAMMPS_PREFIX="$HOME/lammps"
cmake -S "$LAMMPS_SOURCE_ROOT/cmake" -B "$LAMMPS_DIR" \
    -DPKG_PLUGIN=ON -DBUILD_SHARED_LIBS=ON -DLAMMPS_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_PREFIX="$LAMMPS_PREFIX" -DCMAKE_INSTALL_LIBDIR=lib &&
cmake --build "$LAMMPS_DIR" --parallel 4 &&
cmake --install "$LAMMPS_DIR"
```

Use the actual installation prefix and inspect the host's build settings.

```sh
export PATH="$LAMMPS_PREFIX/bin:$PATH"
command -v lmp
lmp -h
grep -E '^(BUILD_MPI|MPI_CXX_COMPILER|LAMMPS_SIZES|LAMMPS_LONGLONG_TO_LONG|PKG_PLUGIN|PKG_KOKKOS|KOKKOS_LAYOUT|KOKKOS_PREC):' "$LAMMPS_DIR/CMakeCache.txt"
```

Verify the release date and update number, integer widths, MPI or serial
interface, required packages and accelerator settings. Changing those
settings requires rebuilding the matching plugin.

## Install the plugin

From the matching DeePMD-kit source root, set `SDK` to the absolute
SDK prefix. Use a separate installation prefix for the plugin. The
build uses Python 3.13 or later to generate the citation header. For
MPI hosts, set `-DMPI_CXX_COMPILER=/path/to/mpicxx` if discovery would
select a different MPI installation.

```sh
export PLUGIN="$HOME/deepmd-plugin"
cmake -S src/integrations/lammps -B build/plugin \
    -DCMAKE_PREFIX_PATH="$SDK" -DLAMMPS_DIR="$LAMMPS_DIR" \
    -DCMAKE_INSTALL_PREFIX="$PLUGIN" &&
cmake --build build/plugin --parallel 4 &&
cmake --install build/plugin
```

## Kokkos pair styles

Ordinary `deepmd` needs no Kokkos. For CUDA device styles, enable
`-DPKG_KOKKOS=ON`, `-DKokkos_ENABLE_CUDA=ON` and the correct Kokkos
GPU architecture in the host. With bundled Kokkos, use its
`lib/kokkos/bin/nvcc_wrapper` as `CMAKE_CXX_COMPILER` and C++20 for
both builds. Configure the plugin with `-DDEEPMD_LAMMPS_KOKKOS=ON`
and `-DKokkos_DIR="$LAMMPS_DIR/lib/kokkos"` or the actual directory of
the host's `KokkosConfig.cmake`. Match its execution space, precision,
layout and architecture. Use a CUDA SDK and a model exported for the
device and neighbor layout required by the selected style.

## MPI for runs on several GPUs

Assign one visible GPU per rank. If MPI cannot accept device pointers,
use `-pk kokkos gpu/aware off` for host staging. Check the same structure
on one and several ranks before starting dynamics. Recheck each setup
after changing the launcher, host or plugin.

## Load the pair styles

Make the SDK and matching LibTorch available in every job. Enable
automatic loading in that shell and inspect the registered styles.

```sh
export LAMMPS_PLUGIN_PATH="$PLUGIN/lib/deepmd_lmp"
printf 'plugin list\n' | lmp -log none
```

Look for `pair style plugin deepmd`. To diagnose a missing style, start
a fresh process with automatic loading disabled. Follow the explicit
loading procedure in `dp skills read deepmd-lammps references/model-deployment.md`
and inspect the first loader error.

## Check the pair style

From a fresh copy of `water/`, prepare `model.pt2` with a CPU entry that
accepts the plugin's neighbor list and supplies energy, forces and virial.
Check the deployment description before running the calculation. An
entry for a complete frame alone cannot accept external candidates.

```sh
lmp -var tag cpu -log cpu.log -in deployment/lammps/water/in.lammps &&
python -m deployment.lammps.water.check model.pt2 cpu
```

The input uses `units metal`, types 1 and 2 for O and H and a single
`run 0`. Check all 192 IDs, atom types, positions, cell, total potential
energy, forces and six pressure components against the same frame in
Python. The pressure comparison uses the predicted virial. Repeat
separately for a compatible CUDA program and Kokkos style.
