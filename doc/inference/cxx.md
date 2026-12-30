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

## Model runtime

Link your application to `libdeepmd_cc` or `libdeepmd_c`. The SDK loads the
model runtime when you open the model. Install the runtime
(`libdeepmd_runtime.so` on Linux) and its operator library
(`libdeepmd_op_pt.so`) from the same build as the SDK. The client itself
does not need to link against PyTorch.

The SDK searches for the runtime in this order.

1. Directories listed in {envvar}`DP_BACKEND_PLUGIN_PATH`, separated by
   `:` on Unix and `;` on Windows.
1. The directory containing `libdeepmd_cc`.
1. The platform's dynamic library search path.

Native installations normally place the libraries together under `lib`.
Python wheels with native clients use `deepmd/lib`. If the runtime is
installed separately, set {envvar}`DP_BACKEND_PLUGIN_PATH` to its directory
before starting your application. Use {envvar}`DP_PLUGIN_PATH` for custom
operator libraries. When using both Python and the SDK in one process,
load the operators from the same installation.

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
`natoms * 9` as the last two arguments. Frozen energy models include
both outputs for bounded and full neighborhoods.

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

For a bounded DPA-1 model without spin, supply all candidates within the
cutoff, even when their count exceeds `sel`. The SDK applies
`pair_exclude_types` before selecting the nearest `sel` neighbors, whether
it builds the list or uses yours. In an external list, row order breaks
distance ties.

When comparing with the [native Python search](python.md#bounded-neighborhoods),
use a model whose `sel` covers all neighbors within the cutoff.
Python's native search applies `pair_exclude_types` after truncation,
so an excluded pair can occupy a slot.

## Query the loaded model

For a canonical graph, `DeepPot::canonical_slab()` or
`DP_DeepPotGetCanonicalSlab` returns the subdivision plan.
A zero `hops` value means subdivision is unavailable. Otherwise include
`hops` neighbor shells around each owned node. Estimate the workspace in
bytes as `fixed_bytes + node_bytes * node_count`, counting replicated
nodes and budgeting separately for caller-owned graph buffers.

For a virtual-spin model, `DeepSpin::virtual_scale()` returns the displacement
multipliers in type-map order. The C function `DP_DeepSpinGetVirtualScale`
returns a borrowed array of `DP_DeepSpinGetNumbTypes` values. It remains
valid until the model is destroyed. For native spin, the C++ vector is
empty and the C function returns `NULL`.

## Dipoles and polarizabilities

Use `deepmd::DeepTensor` to evaluate one frame of a [dipole or
polarizability model](../model/train-fitting-tensor.md) frozen to `.pt2`.
Choose a model without spin, frame parameters or atomic parameters.
For example, evaluate a water molecule with type map `["O", "H"]`
and an empty cell for nonperiodic boundaries.

```cpp
#include <deepmd/DeepTensor.h>
#include <vector>

int main() {
  deepmd::DeepTensor model("dipole.pt2");
  std::vector<double> coord{0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0};
  std::vector<int> atype{0, 1, 1};
  std::vector<double> box, global, atomic;
  model.compute(global, atomic, coord, atype, box);
}
```

The [header-only interface](#header-only-c-library-interface-recommended)
provides the same calls through `deepmd::hpp::DeepTensor`.

For `N` sites, `atomic` has shape `(N, D)` and `global` has shape `(D,)`.
The width `D` is 3 for a dipole and 9 for a row-major polarizability matrix.
For a differentiable model, use `compute(global, force, virial, atomic, atom_virial, coord, atype, box)` to include component-wise derivatives.
The negative coordinate derivatives (`force`) have shape `(D, N, 3)`.
The negative deformation derivatives (`virial`) have shape `(D, 9)`, with
per-site contributions (`atom_virial`) of shape `(D, N, 9)`. All arrays
are flat in row-major order.

For an external neighbor list, append `nghost` and the `InputNlist` to the
call. The last `nghost` sites are images. Their atomic tensors and those of
excluded atoms are zero. Derivatives retain ghost contributions for reverse
communication to the owners.

In C, open the model with `DP_NewDeepTensor` and use
`DP_DeepTensorComputeTensor` for atomic tensors or `DP_DeepTensorCompute`
for global values and optional derivatives. Pass `NULL` for unwanted
outputs. The library allocates the atomic tensor array. Supply the other
output buffers yourself. Check `DP_DeepTensorCheckOK` before reading the
results and free its message with `DP_DeleteChar`. Release the atomic
array with `DP_DeleteDouble` or, for the single-precision functions ending
in `f`, `DP_DeleteFloat`. Close the model with `DP_DeleteDeepTensor`.
