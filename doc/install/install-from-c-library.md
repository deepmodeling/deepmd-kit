# Install from a C library

The C library package provides the headers and shared libraries needed to
build clients such as the [LAMMPS plugin](install-lammps.md) and the
[i-PI driver](install-ipi.md). Building a client against an installed
package requires no PyTorch headers or CUDA compiler.

Download `libdeepmd_c.tar.gz` for the desired version from the
[releases page](https://github.com/deepmodeling/deepmd-kit/releases).
Extract it in a dedicated directory.

```bash
tar xzf libdeepmd_c.tar.gz
export DEEPMD_C_ROOT="$PWD/libdeepmd_c"
```

## Install the model runtime

The Linux package includes `libdeepmd_backend_ptexpt.so` and
`libdeepmd_op_pt.so`. Install LibTorch separately to run a model.
Use the exact PyTorch version used to build the package and a compatible
device variant. The package excludes the CUDA runtime and cuDNN.

Use the supplied script to download the matching LibTorch and add it to
the dynamic library search path.

```bash
cd "$DEEPMD_C_ROOT"
./download_libtorch.sh
. ./libtorch_env.sh
```

Source `libtorch_env.sh` in each shell or job that runs the client. If you
already have the matching LibTorch, add its `lib` directory to
`LD_LIBRARY_PATH` instead.

## Build a client

Run the following commands from the root of the DeePMD-kit checkout.
This installs the `dp_ipi` client into a separate prefix. To also build
the LAMMPS plugin, pass `-DLAMMPS_SOURCE_ROOT=/path/to/lammps` when
configuring the build.

```bash
cmake -S source -B build-client \
    -DDEEPMD_C_ROOT="$DEEPMD_C_ROOT" \
    -DCMAKE_INSTALL_PREFIX="$HOME/deepmd-client"
cmake --build build-client --parallel 4
cmake --install build-client
```

:::{cmake:variable} DEEPMD_C_ROOT

Set this CMake path to the installed C package prefix containing `include`
and `lib` or `lib64`. CMake uses the existing C library and skips discovery
of PyTorch and device toolkits. Keep the C package available at run time.
:::
