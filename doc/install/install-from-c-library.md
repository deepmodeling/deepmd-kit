# Use an installed C library

Use this route to compile a simulator client against an existing SDK.
You need C and C++ compilers and CMake. The client build uses the
installed headers and libraries, so it can run without PyTorch headers
or a CUDA compiler.

## Locate the library

For a [local SDK](install-from-source.md#install-deepmd-kits-c-interface),
set `DEEPMD_C_ROOT` to its installation prefix. To use a prebuilt Linux
package, obtain `libdeepmd_c.tar.gz` for your version from the
[release assets](https://github.com/deepmodeling/deepmd-kit/releases)
and extract it in an empty directory.

```bash
tar xzf libdeepmd_c.tar.gz
export DEEPMD_C_ROOT="$PWD/libdeepmd_c"
```

The prefix must contain `include/deepmd/c_api.h` and the C library in
`lib` or `lib64`. Keep it available after installing the client.

## Supply the model runtime

The Linux archive includes `libdeepmd_runtime.so` and
`libdeepmd_op_pt.so`. Model evaluation also needs the matching LibTorch
release and device variant. For a GPU runtime, supply compatible CUDA
and cuDNN libraries. These dependencies are external to the archive.

Use the supplied script to download LibTorch and prepare its library path.

```bash
(cd "$DEEPMD_C_ROOT" && ./download_libtorch.sh)
. "$DEEPMD_C_ROOT/libtorch_env.sh"
```

Source `libtorch_env.sh` in every shell or job that runs the client.
If you already have the matching LibTorch, add its `lib` directory to
`LD_LIBRARY_PATH` instead.

## Build a client

From the DeePMD-kit repository root, install the i-PI client to a separate
prefix. Keep this prefix distinct from the existing C library.

```bash
cmake -S . -B build/client \
    -DDEEPMD_C_ROOT="$DEEPMD_C_ROOT" \
    -DCMAKE_INSTALL_PREFIX="$HOME/deepmd-client"
cmake --build build/client --parallel 4
cmake --install build/client --component sdk
"$HOME/deepmd-client/bin/dp_ipi"
```

Expect a usage message with an input script argument. To evaluate a
configuration, follow the [i-PI socket setup](../third-party/ipi.md).
Use the original `DEEPMD_C_ROOT` prefix to supply the C library for the
[LAMMPS plugin](install-lammps.md#install-lammps-plugin-mode)
or the [Node.js module](install-nodejs.md).
