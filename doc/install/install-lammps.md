# Install LAMMPS

An AI agent can build LAMMPS with the DeePMD-kit module and Kokkos. DPA4/SeZM
and DPA4C use `pair_style deepmd/kk`; native-spin DPA4 and compressed
native-spin DPA4C models use `pair_style dpa4spin/kk`. See
[Install with an AI agent](install-with-agent.md).

Choose built-in mode to compile the pair styles into LAMMPS. In plugin
mode, build LAMMPS and the DeePMD-kit plugin separately and load the
plugin at runtime.

For `dpa4spin/kk`, use LAMMPS 4 Jul 2026 or newer in place of the 2025 release
shown in the examples below. Configure both LAMMPS and the DeePMD-kit plugin
with `CMAKE_CXX_STANDARD=20`, and build the plugin against that same LAMMPS
source and Kokkos build. This requirement does not apply to the host
`dpa4spin` pair style.

Install the [native SDK](install-from-source.md#install-deepmd-kits-c-interface)
and set `deepmd_root` to its installation prefix. Set `deepmd_source_dir`
to the root of the DeePMD-kit checkout. For plugin mode, you can also
set `deepmd_root` to an [installed C package](install-from-c-library.md).

Download the desired LAMMPS release into a fresh working directory. Use a
separate source tree for each build mode.

```bash
wget https://github.com/lammps/lammps/archive/stable_22Jul2025_update2.tar.gz
tar xf stable_22Jul2025_update2.tar.gz
export lammps_root="$PWD/lammps-stable_22Jul2025_update2"
```

## Install LAMMPS's DeePMD-kit module (built-in mode)

### With CMake

Include the DeePMD-kit build rules once at the end of the LAMMPS
`cmake/CMakeLists.txt` file. The build uses the C library installed
under `deepmd_root`.

```bash
echo "include($deepmd_source_dir/source/lmp/builtin.cmake)" >> "$lammps_root/cmake/CMakeLists.txt"
cmake -S "$lammps_root/cmake" -B "$lammps_root/build" \
    -DLAMMPS_INSTALL_RPATH=ON -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_INSTALL_PREFIX="$deepmd_root" -DCMAKE_PREFIX_PATH="$deepmd_root"
cmake --build "$lammps_root/build" --parallel 4
cmake --install "$lammps_root/build"
"$deepmd_root/bin/lmp" -h
```

For the GPU-resident pair styles, add `-DPKG_KOKKOS=ON` and configure the
[Kokkos package](https://docs.lammps.org/Build_extras.html#kokkos)
for the target GPU before building.

### With Make

Stage the `USER-DEEPMD` package in the native SDK build directory. Copy it
to the LAMMPS sources and enable `EXTRA-FIX` before enabling DeePMD-kit.

```bash
cmake --build "$deepmd_source_dir/source/build" --target lammps
cd "$lammps_root/src"
cp -r "$deepmd_source_dir/source/build/USER-DEEPMD" .
make yes-extra-fix
make yes-user-deepmd
make mpi -j4
./lmp_mpi -h
```

To remove the package, run `make no-user-deepmd` from the same directory.

## Install LAMMPS (plugin mode)

Plugin mode requires LAMMPS 8 Apr 2021 or newer. Build LAMMPS with the
`PLUGIN` package and shared libraries enabled. For the GPU-resident pair
styles, also enable `PKG_KOKKOS` and configure Kokkos for the target GPU.

```bash
cmake -S "$lammps_root/cmake" -B "$lammps_root/build" \
    -DPKG_PLUGIN=ON -DLAMMPS_INSTALL_RPATH=ON -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_INSTALL_PREFIX="$HOME/lammps" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$lammps_root/build" --parallel 4
cmake --install "$lammps_root/build"
"$HOME/lammps/bin/lmp" -h
```

Use the same LAMMPS sources and build directory for the plugin. For a
Kokkos build, add `-DDEEPMD_LAMMPS_KOKKOS=ON` and set `Kokkos_DIR` to the
Kokkos package exported by that LAMMPS build.

To build the plugin against the installed C library, configure a separate
build from the DeePMD-kit checkout.

```bash
cd "$deepmd_source_dir"
cmake -S source -B build-plugin \
    -DDEEPMD_C_ROOT="$deepmd_root" \
    -DLAMMPS_SOURCE_ROOT="$lammps_root" \
    -DLAMMPS_DIR="$lammps_root/build" \
    -DCMAKE_INSTALL_PREFIX="$HOME/deepmd-plugin"
cmake --build build-plugin --parallel 4
cmake --install build-plugin
```

The plugin is installed under `$HOME/deepmd-plugin/lib`. This separate
prefix keeps the original SDK metadata intact. Make the
[native runtime libraries](../inference/cxx.md) available to the dynamic
linker before launching LAMMPS. For the example release, enable automatic
plugin loading with the following setting.

```bash
export LAMMPS_PLUGIN_PATH="$HOME/deepmd-plugin/lib/deepmd_lmp"
```

See [LAMMPS commands](../third-party/lammps-command.md) for explicit plugin
loading and pair style examples.

## MPI for runs on several GPUs

With the KOKKOS package, each MPI rank of LAMMPS uses one GPU and keeps its atom data in GPU memory, and the ranks exchange atom data at every step. Build LAMMPS and the DeePMD-kit C++ interface against the same MPI library, one that can access GPU memory (CUDA-aware MPI), such as Open MPI with UCX. When LAMMPS detects an MPI library without CUDA support, such as the MPICH package of conda-forge, it turns GPU-aware communication off and copies the positions and forces through host memory at every step. An MPI library that LAMMPS cannot identify is assumed to support CUDA; if it does not, run LAMMPS with `-pk kokkos gpu/aware off`.

The Open MPI package of conda-forge is built with CUDA support but disables it by default; `ompi_info --all | grep opal_built_with_cuda_support` shows whether an Open MPI installation was built with it. Install the package in an environment of its own:

```bash
conda create -n openmpi -c conda-forge openmpi ucx
```

Configure LAMMPS and the DeePMD-kit C++ interface in new build directories with both compiler wrappers of that environment, `-D MPI_C_COMPILER=${mpi_root}/bin/mpicc -D MPI_CXX_COMPILER=${mpi_root}/bin/mpicxx`, where `${mpi_root}` is its prefix; CMake finds the MPI of each language separately. Launch a run on several GPUs with the `mpirun` of that installation:

```bash
mpirun --mca opal_cuda_support 1 --mca pml ucx -x UCX_MEMTYPE_CACHE=n -np 2 lmp -k on g 2 -sf kk -in in.lammps
```

The first option enables the CUDA support of Open MPI for the launch. The second selects UCX, which moves GPU buffers between the GPUs directly; Open MPI selects it by itself only on a node with an InfiniBand or RoCE adapter, and elsewhere, such as in a virtual machine without one, copies GPU buffers through host memory, which makes runs on several GPUs much slower. With `UCX_MEMTYPE_CACHE=n`, UCX queries the memory type of every buffer instead of taking it from a cache that can report a GPU buffer as host memory and make UCX abort.

On a node with an InfiniBand or RoCE adapter, UCX may split every large message between two GPUs of the node across the direct GPU-to-GPU path and the adapter, whose share is far slower and holds up the whole message. Two more options keep each message on a single path, which the GPUs write directly:

```bash
mpirun --mca opal_cuda_support 1 --mca pml ucx -x UCX_MEMTYPE_CACHE=n -x UCX_MAX_RNDV_RAILS=1 -x UCX_RNDV_SCHEME=put_zcopy -np 4 lmp -k on g 4 -sf kk -in in.lammps
```

Models of several message-passing blocks exchange atom features at every block of every step and gain the most from them.

Launch a run on a single MPI rank without these options: it exchanges no atom data, and the CUDA support of the MPI library slows the steps of a small system down noticeably.
