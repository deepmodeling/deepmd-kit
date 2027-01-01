# Call a deployed model from C or C++

Use `dp skills read deepmd-install references/native.md` to set
`deepmd_root` to the SDK prefix and prepare the matching runtime.
Use `dp skills read deepmd-freeze` to export for the execution device.
Start in `water/` with the CPU `model.pt2` from
`dp skills read deepmd-simulation`. The example sources, shared
`water.h` and `CMakeLists.txt` are under `deployment/native/`.

## Build the packaged clients

Use CMake 3.25.2 or newer and compilers supporting C99 and C++11.
Run these commands with either a full SDK or a standalone C package.

```sh
cmake -S deployment/native -B native-build -DCMAKE_PREFIX_PATH="$deepmd_root" &&
cmake --build native-build &&
./native-build/infer_water_c model.pt2 &&
./native-build/infer_water_hpp model.pt2 &&
./native-build/infer_water_nlist model.pt2
```

A full SDK also provides the native C++ target.

```sh
./native-build/infer_water_cc model.pt2
```

Compare the total energy, all three force vectors and the three virial
rows. For this CPU example expect about −465.664 eV and a first force
near `[0.07158, 0.19909, 0]` eV/Å. The programs use one H–O–H molecule
in a periodic 10 Å cube. With model order O, H, the molecule's type
indices are `[1, 0, 1]`. Use this Python calculation on the same
molecule to check the clients, including Node.js.

```python
import numpy as np
from deepmd.infer import DeepPot

xyz = np.array([[5.9572, 5, 5], [5, 5, 5], [4.76, 5.927, 5]])
with DeepPot("model.pt2") as model:
    print(model.get_type_map())
    e, f, w = model.eval(xyz[None], (10 * np.eye(3))[None], [1, 0, 1])
print(e.item(), f[0], w.reshape(3, 3))
```

If configuration fails, check the installed CMake package and start
with a fresh build directory after switching SDKs. If the program links
but cannot load a model, check `libdeepmd_runtime`, `libdeepmd_op_pt` and
their dependencies as described in the installation guide.

Expect `['O', 'H']` and a `cpu` target in `dp show model.pt2 deployment`. A CUDA
package requires a compatible GPU. The SDK uses the constructor's GPU rank
(default zero) modulo the number of visible devices. Check the visible GPU
order in each process and compare predictions with Python on that device.

## Choose an interface

Use `find_package(DeePMD REQUIRED)` and link the target for your interface.
The examples pass flat arrays in row-major order. Reuse a loaded model
for repeated calls.

| Example               | Header              | Interface              | CMake target        |
| --------------------- | ------------------- | ---------------------- | ------------------- |
| `infer_water.c`       | `deepmd/c_api.h`    | `DP_DeepPotCompute2`   | `DeePMD::deepmd_c`  |
| `infer_water_hpp.cpp` | `deepmd/deepmd.hpp` | `deepmd::hpp::DeepPot` | `DeePMD::deepmd_c`  |
| `infer_water.cpp`     | `deepmd/DeepPot.h`  | `deepmd::DeepPot`      | `DeePMD::deepmd_cc` |

For `B` frames of `N` atoms with the same type sequence, pass `3BN`
Cartesian coordinates in Å, `N` integer types and `9B` cell components in
Å with lattice vectors as rows. For open systems pass a null cell in C
or an empty vector in C++. Force components follow input atom order
with `x y z` for each atom. Virials use `xx xy xz yx yy yz zx zy zz`.

The C++ clients resize output vectors. Keep each output separate
from the inputs and other outputs. In C, allocate space for `B`
energies in eV, `3BN` force components in eV/Å and `9B` virial components
in eV. Optional atomic energy and atomic virial buffers take `BN` and
`9BN` values. Pass `NULL` for each unwanted atomic field. Request atomic
virials only if the export includes them. Call `DP_DeepPotCheckOK` immediately
after loading, setting the charge and multiplicity, or computing. Stop on
a null pointer or a nonempty message. Free each returned
string with `DP_DeleteChar`, including an empty success message, and
release the model with `DP_DeleteDeepPot`.

Read `DP_DeepPotGetTypeMap` before assigning indices and release the
returned string with `DP_DeleteChar`. For extra inputs,
query `DP_DeepPotGetDimFParam` and `DP_DeepPotGetDimAParam`
and pass a vector of the corresponding width per frame or per atom per
frame. For charge-conditioned models, query `DP_DeepPotGetDimChgSpin`
and set the charge and multiplicity with `DP_DeepPotSetChargeSpin` in C
or `set_charge_spin` in C++. A model with the state folded into its tables,
such as compressed DPA4C, serves one state at a time. Group frames by state
and call the setter before each change if the archive can rebuild its
tables. For fixed tables, the query returns zero and the model serves
only the stored state. Only models that read charge and multiplicity
as runtime inputs accept different per-frame conditions in
`DP_DeepPotCompute3`.

Magnetic models use `DeepSpin` with one moment vector per atom, including
zeros on nonmagnetic atoms. For units and conversions, see
`dp skills read deepmd-interactions references/spin.md`.

## Supply an external neighbor list

`infer_water_nlist.cpp` provides two neighbors per center. With this
geometry and a 6 Å cutoff no periodic image is in range. In the
`compute` call the zero before the neighbor list is the ghost count.
The final zero, `ago`, signals a rebuilt list.

For an external list, evaluate one frame per call. Keep the center indices,
counts and neighbor rows alive. Include every candidate within the cutoff,
even if a model applies a smaller quota. Append any required image atoms
as ghosts and supply their owner mapping. Use `ago=0` whenever membership
or indexing changes. This rereads the list at its original addresses.
If the number of center rows or a pointer supplied to the constructor
changes, recreate the list handle and restore its mask and mapping.

Allocate every per-atom output for all input rows, including ghosts.
Complete single-domain graphs already fold periodic images onto owners.
For bounded or distributed graphs that retain ghost rows, add their
forces, magnetic forces and atomic virials to their owners exactly once.

If the model uses atomic parameters, supply one row per owned atom.
Include ghost rows as well if `DP_DeepPotIsAParamNAll(dp)` returns true.
For `DeepSpin`, query `DP_DeepSpinIsAParamNAll` instead.

For a distributed frame, install any charge and multiplicity with the
setter before querying `DP_DeepBaseModelRequiresGlobalNatoms` on the
`GetBase` view. A per-call condition leaves the query unchanged.
If required, use `DP_DeepBaseModelSetGlobalNatoms` on every rank with
the global count of mapped physical atoms. Exclude ghosts and virtual
sites. Repeat the query after a state change. Pass zero to restore
per-frame counting for complete frames.

To batch frames, let the model build the lists internally. For distributed
dynamics, see `dp skills read lammps-deepmd`.

## Supply a graph in GPU memory

If your application builds the graph in GPU memory, check the graph and
buffer requirements in `deepmd/c_api.h`. For
`DP_DPA4ComputeCanonicalGraphGPU2` and
`DP_DPA4SpinComputeCanonicalGraphGPU2`, passing a null stream waits for
the current stream before return. With an external stream, keep the
model and borrowed buffers alive until the submitted work finishes.
Serialize each host call and its status check across all views of one
handle. Use separate handles for concurrent host calls. GPU work on
one handle runs in submission order across streams.
