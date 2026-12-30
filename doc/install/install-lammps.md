# Install LAMMPS

An AI agent can build LAMMPS with the DeePMD-kit module and Kokkos. DPA4/SeZM
and DPA4C use `pair_style deepmd/kk`; native-spin DPA4 and compressed
native-spin DPA4C models use `pair_style dpa4spin/kk`. See
[Install with an AI agent](install-with-agent.md).

There are two ways to install LAMMPS: the built-in mode and the plugin mode. The built-in mode builds LAMMPS along with the DeePMD-kit and DeePMD-kit will be loaded automatically when running LAMMPS. The plugin mode builds LAMMPS and a plugin separately, so one needs to use `plugin load` command to load the DeePMD-kit's LAMMPS plugin library.

For `dpa4spin/kk`, use LAMMPS 4 Jul 2026 or newer in place of the 2025 release
shown in the examples below. Configure both LAMMPS and the DeePMD-kit plugin
with `CMAKE_CXX_STANDARD=20`, and build the plugin against that same LAMMPS
source and Kokkos build. This requirement does not apply to the host
`dpa4spin` pair style.

## Install LAMMPS's DeePMD-kit module (built-in mode)

Before following this section, [DeePMD-kit C++ interface](install-from-source.md) should have be installed.

DeePMD-kit provides a module for running MD simulations with LAMMPS. Now make the DeePMD-kit module for LAMMPS.

```bash
cd $deepmd_source_dir/source/build
make lammps
```

DeePMD-kit will generate a module called `USER-DEEPMD` in the `build` directory, which supports either double or single float precision interface. Now download the LAMMPS code, and uncompress it.

```bash
cd /some/workspace
wget https://github.com/lammps/lammps/archive/stable_22Jul2025_update2.tar.gz
tar xf stable_22Jul2025_update2.tar.gz
```

The source code of LAMMPS is stored in the directory `lammps-stable_22Jul2025_update2`.

Then, you can [build LAMMPS](https://docs.lammps.org/Build.html) with either make or CMake.

### With make

Now go into the LAMMPS code and copy the DeePMD-kit module like this

```bash
cd lammps-stable_22Jul2025_update2/src/
cp -r $deepmd_source_dir/source/build/USER-DEEPMD .
make yes-kspace
make yes-extra-fix
make yes-user-deepmd
```

You can enable any other package you want. Now build LAMMPS

```bash
make mpi -j4
```

If everything works fine, you will end up with an executable `lmp_mpi`.

```bash
./lmp_mpi -h
```

The DeePMD-kit module can be removed from the LAMMPS source code by

```bash
make no-user-deepmd
```

### With CMake

Now go into the LAMMPS directory and create a directory called `build`:

```bash
mkdir -p lammps-stable_22Jul2025_update2/build/
cd lammps-stable_22Jul2025_update2/build/
```

Patch the LAMMPS `CMakeLists.txt` file:

```bash
echo "include(${deepmd_source_dir}/source/lmp/builtin.cmake)" >> ../cmake/CMakeLists.txt
```

It's expected to see one extra line in the end of `CMakeLists.txt`.

Now build LAMMPS. You can install any other package you want.

```bash
cmake -D LAMMPS_INSTALL_RPATH=ON -D BUILD_SHARED_LIBS=yes -D CMAKE_INSTALL_PREFIX=${deepmd_root} -DCMAKE_PREFIX_PATH=${deepmd_root} ../cmake
make -j4
make install
```

To build the GPU-resident pair styles `deepmd/kk` and `dpa4spin/kk`, enable the
LAMMPS Kokkos package. The pair styles use the DeePMD C API:

```bash
cmake -D PKG_KOKKOS=ON \
    -D LAMMPS_INSTALL_RPATH=ON -D BUILD_SHARED_LIBS=yes \
    -D CMAKE_INSTALL_PREFIX=${deepmd_root} \
    -D CMAKE_PREFIX_PATH=${deepmd_root} ../cmake
```

If everything works fine, you will end up with an executable `${deepmd_root}/bin/lmp`.

```bash
${deepmd_root}/bin/lmp -h
```

## Install LAMMPS (plugin mode)

Starting from `8Apr2021`, LAMMPS also provides a plugin mode, allowing one to build LAMMPS and a plugin separately.

Now download the LAMMPS code (`8Apr2021` or later), and uncompress it:

```bash
cd /some/workspace
wget https://github.com/lammps/lammps/archive/stable_22Jul2025_update2.tar.gz
tar xf stable_22Jul2025_update2.tar.gz
```

The source code of LAMMPS is stored in the directory `lammps-stable_22Jul2025_update2`. The directory of the source code should be specified as the CMAKE argument `LAMMPS_SOURCE_ROOT` during installation of the DeePMD-kit C++ interface. Now go into the LAMMPS directory and create a directory called `build`

```bash
mkdir -p lammps-stable_22Jul2025_update2/build/
cd lammps-stable_22Jul2025_update2/build/
```

Now build LAMMPS. Note that `PLUGIN` must be enabled, and `BUILD_SHARED_LIBS` must be set to `yes`. You can install any other package you want.

```bash
cmake -D PKG_PLUGIN=ON -D LAMMPS_INSTALL_RPATH=ON -D BUILD_SHARED_LIBS=yes -D CMAKE_INSTALL_PREFIX=${deepmd_root} -D CMAKE_INSTALL_LIBDIR=lib -D CMAKE_INSTALL_FULL_LIBDIR=${deepmd_root}/lib ../cmake
make -j4
make install
```

Configure LAMMPS with `PKG_KOKKOS=ON`, then configure the DeePMD plugin with
`DEEPMD_LAMMPS_KOKKOS=ON` and `Kokkos_DIR` pointing to the Kokkos package
exported by the LAMMPS build. This registers the GPU-resident pair styles
`deepmd/kk` and `dpa4spin/kk`; the plugin and built-in integrations use the same
C API device-graph interface.

The experimental CUDA step driver is disabled by default. To build it for
`deepmd/kk`, use a LAMMPS host with the Kokkos step driver v2 interface,
MPI 3 or newer, `KOKKOS_PREC=double`, and `KOKKOS_LAYOUT=LEGACY`. Configure
the DeePMD plugin with a C++20 compiler, CUDA-enabled Kokkos,
`-DDEEPMD_LAMMPS_KOKKOS=ON -DDP_USING_C_API=OFF -DDEEPMD_LAMMPS_RESIDENT=ON`.
The pair style and input commands stay the same. The driver uses MPI for
halo transfers by default. To build with UCP support, also pass
`-DDEEPMD_LAMMPS_UCP=ON` and make UCX 1.16 or newer available to pkg-config.

If everything works fine, you will end up with an executable `${deepmd_root}/bin/lmp`.

```bash
${deepmd_root}/bin/lmp -h
```

> [!NOTE]
> If `${tensorflow_root}`, `${deepmd_root}`, or the path to TensorFlow Python package if applicable is different from the prefix of LAMMPS, you need to append the library path to [`RUNPATH`](https://man7.org/linux/man-pages/man8/ld.so.8.html) of `liblammps.so`. For example, use patchelf >= 0.13
>
> ```sh
> patchelf --add-rpath "${tensorflow_root}/lib" liblammps.so
> ```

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
