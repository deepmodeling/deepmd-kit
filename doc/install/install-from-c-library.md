# Use an installed C library

To compile a simulator client against an existing SDK, use C and C++
compilers and CMake 3.25.2 or later. The build uses the installed headers
and libraries, so it can run without PyTorch headers or a CUDA compiler.

## Locate the library

For a [local SDK](install-from-source.md#install-deepmd-kits-c-interface),
set `deepmd_root` to its installation prefix. The prebuilt package targets
CPU inference on Linux x86-64. For this platform, obtain
`libdeepmd_c.tar.gz` for your version from the
[release assets](https://github.com/deepmodeling/deepmd-kit/releases)
and extract it in an empty directory.

```bash
tar xzf libdeepmd_c.tar.gz
export deepmd_root="$PWD/libdeepmd_c"
```

Keep the complete `include/deepmd/` directory and the C library in
`lib` or `lib64` under the same prefix. Keep this installation available
after installing the client.

## Supply the model runtime

The Linux archive includes `libdeepmd_runtime.so` and
`libdeepmd_op_pt.so`. The startup message `build variant: cuda` describes
the core library. This archive runs CPU `.pt2` models in one process
with CPU LibTorch. For CUDA or MPI model execution,
[build the SDK from source](install-from-source.md) with the matching
LibTorch and communication libraries.

For the prebuilt Linux archive, run the bundled script to obtain matching
LibTorch libraries.

```bash
(cd "$deepmd_root" && ./download_libtorch.sh)
. "$deepmd_root/libtorch_env.sh"
```

Source `libtorch_env.sh` in every shell or job that runs the client.
If you already have the matching LibTorch, add its `lib` directory to
`LD_LIBRARY_PATH` instead.

## Build a client

From the DeePMD-kit repository root, install the i-PI client to a separate
prefix. Keep this prefix distinct from the existing C library. Use a separate
build directory for each installation prefix so that each client has its own
uninstall manifest.

```bash
cmake -S . -B build/client \
    -DDEEPMD_C_ROOT="$deepmd_root" \
    -DCMAKE_INSTALL_PREFIX="$HOME/deepmd-client" &&
cmake --build build/client --parallel 4 &&
cmake --install build/client --component sdk &&
"$HOME/deepmd-client/bin/dp_ipi"
```

Expect a usage message with an input script argument. To evaluate a
configuration, follow the [i-PI socket setup](../third-party/ipi.md).
Use the original `deepmd_root` prefix to supply the C library for the
[LAMMPS plugin](install-lammps.md#install-lammps-plugin-mode)
or the [Node.js module](install-nodejs.md).
