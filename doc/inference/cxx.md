# C/C++ interface

[Freeze the model](../freeze/freeze.md) to a `.pt2` file on the device type
used for inference. Pass the path to the file on disk. The examples use
`model.pt2` with the type map `["O", "H"]` and a water molecule in a periodic
cell. Coordinates and cell vectors are in Å. Energy and virial are in eV,
and forces are in eV/Å.

Run the commands in [examples/infer_water](../../examples/infer_water/) with
your model saved as `model.pt2`. Each program also accepts a model path as
its first argument. The compilation commands assume a Linux [SDK installation](../install/install-from-source.md#install-deepmd-kits-c-interface)
under `$deepmd_root`. See [Environment variables](../env.md) for runtime settings.

## C++ interface

In `infer_water.cpp`, the vectors `f` and `v` hold the
forces in input atom order and the nine components of the virial.
See {cpp:class}`deepmd::DeepPot` for details.

```{literalinclude} ../../examples/infer_water/infer_water.cpp
---
language: cpp
---
```

```sh
c++ infer_water.cpp -L "$deepmd_root/lib" -I "$deepmd_root/include" -ldeepmd_cc -Wl,-rpath="$deepmd_root/lib" -o infer_water
./infer_water
```

## Backend plugins

Link your application to `libdeepmd_cc` or `libdeepmd_c`. The SDK loads the
model runtime when you open the model. Install the runtime
(`libdeepmd_backend_ptexpt.so` on Linux) and its operator library
(`libdeepmd_op_pt.so`) from the same build as the SDK. The client itself
does not need to link against PyTorch.

The SDK searches for the runtime in this order.

1. Directories listed in {envvar}`DP_BACKEND_PLUGIN_PATH`, separated by
   `:` on Unix and `;` on Windows.
1. The directory containing `libdeepmd_cc`.
1. The platform's dynamic library search path.

Native installations normally place the libraries together under `lib`.
Python wheels use `deepmd/lib`. If the runtime is installed separately,
set {envvar}`DP_BACKEND_PLUGIN_PATH` to its directory before starting your
application. Use {envvar}`DP_PLUGIN_PATH` for custom operator libraries.

## C interface

In `infer_water.c`, allocate output arrays before calling
{cpp:func}`DP_DeepPotCompute2`. This example evaluates one frame of three
atoms and passes `NULL` for the unused frame and atom parameters and
per-atom outputs.

```{literalinclude} ../../examples/infer_water/infer_water.c
---
language: c
---
```

For per-atom energies and virials, supply arrays of length `natoms` and
`natoms * 9` as the last two arguments. For a fixed-size neighbor list,
[freeze with `--atomic-virial`](../freeze/freeze.md#choose-the-neighborhood)
before requesting either output.

```sh
cc infer_water.c -L "$deepmd_root/lib" -I "$deepmd_root/include" -ldeepmd_c -Wl,-rpath="$deepmd_root/lib" -o infer_water
./infer_water
```

## Header-only C++ library interface (recommended)

The header-only C++ interface uses the C library's ABI. Link
`infer_water_hpp.cpp` against `libdeepmd_c`.
See {cpp:class}`deepmd::hpp::DeepPot` for the available methods.

```{literalinclude} ../../examples/infer_water/infer_water_hpp.cpp
---
language: cpp
---
```

```sh
c++ infer_water_hpp.cpp -L "$deepmd_root/lib" -I "$deepmd_root/include" -ldeepmd_c -Wl,-rpath="$deepmd_root/lib" -o infer_water_hpp
./infer_water_hpp
```

### Supply an external neighbor list

In [`infer_water_nlist.cpp`](../../examples/infer_water/infer_water_nlist.cpp),
each row lists the neighbors of one central atom. The first zero in the
`compute` call specifies that there are no ghost atoms. The last zero
tells the model that the list has been rebuilt.

```{literalinclude} ../../examples/infer_water/infer_water_nlist.cpp
---
language: cpp
start-after: // neighbor list
end-before: std::printf
dedent: 2
---
```

Keep the neighbor vectors alive while using the list. If atoms interact
across a periodic boundary, include the required periodic images as
ghost atoms and provide their mapping to real atoms.
