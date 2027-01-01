# Predict with C and C++

Use a [model compiled for the deployment device](../freeze/freeze.md) with either the [native SDK](../install/install-from-source.md) or the [standalone C package](../install/install-from-c-library.md). The examples below use `model.pt2` from the {ref}`water example <water-example>`. They evaluate one H–O–H molecule in a periodic 10 Å cube. The [Python example](python.md) uses the entire 192-atom training frame, so its total energy differs.

## Build and run the examples

Run from the extracted `water/` directory or a writable copy of `examples/` in a source checkout. Keep `model.pt2` beside `deployment/`. Set `deepmd_root` to the SDK installation prefix and make the [model runtime](#model-runtime) available. Use CMake 3.25.2 or later and compilers that support C99 and C++11. Both installations support these three clients.

```{include} ../../examples/deployment/native/README.md
---
start-after: <!-- native-build -->
end-before: <!-- /native-build -->
---
```

The full SDK also builds the native C++ client.

```{include} ../../examples/deployment/native/README.md
---
start-after: <!-- native-cpp -->
end-before: <!-- /native-cpp -->
---
```

The programs should agree on the total energy in eV, three force vectors in eV/Å and the three rows of the virial in eV. For the DPA4C Nano CPU run, expect approximately −465.664 eV and a force on the first hydrogen near `[0.07158, 0.19909, 0]` eV/Å.

The shared `water.h` supplies coordinates and cell vectors in Å. The nearest periodic image is about 8.85 Å away, beyond the model's 6 Å cutoff. The type map is O, H, so the H–O–H input order uses indices `1, 0, 1`.

```{literalinclude} ../../examples/deployment/native/water.h
---
language: c
start-at: static const double xyz
end-at: static const int types
---
```

## Choose a client interface

| Client                               | Header              | CMake target        |
| ------------------------------------ | ------------------- | ------------------- |
| C                                    | `deepmd/c_api.h`    | `DeePMD::deepmd_c`  |
| Header-only C++ wrapper of the C API | `deepmd/deepmd.hpp` | `DeePMD::deepmd_c`  |
| Native C++                           | `deepmd/DeepPot.h`  | `DeePMD::deepmd_cc` |

### C interface

Allocate output buffers before calling {c:func}`DP_DeepPotCompute2`. The two counts are the number of frames and the number of atoms per frame. This example has no frame or atomic parameters. It passes `NULL` for the optional per-atom outputs.

```{literalinclude} ../../examples/deployment/native/infer_water.c
---
language: c
---
```

For $B$ frames and $N$ atoms per frame, reserve $B$ energies, $3BN$ force components and $9B$ virial components. To obtain the atomic contributions, supply the last two buffers with lengths $BN$ and $9BN$. Check `DP_DeepPotCheckOK` after loading and computing. Release each returned message with `DP_DeleteChar`, including an empty message.

### Header-only C++ interface

Use {cpp:class}`deepmd::hpp::DeepPot` with either the full SDK or the standalone C package. Both C++ interfaces resize output vectors. Use a separate vector for each result and keep output storage distinct from all inputs.

```{literalinclude} ../../examples/deployment/native/infer_water_hpp.cpp
---
language: cpp
---
```

### Native C++ interface

Use {cpp:class}`deepmd::DeepPot` with the full SDK. Both C++ interfaces return forces in input atom order and the virial in row-major order, `xx xy xz yx yy yz zx zy zz`.

```{literalinclude} ../../examples/deployment/native/infer_water.cpp
---
language: cpp
---
```

## Supply an external neighbor list

With an external neighbor list, call `DeepPot` or `DeepSpin` once per frame, even if the neighbors stay the same. In C, pass `nframes = 1` to the corresponding `ComputeNList` functions that take a frame count. To evaluate a batch, omit the external list and let the model build the neighbors for each frame.

Each row lists the neighbors of a central atom. In this example each atom has two neighbors. The first zero after `cell` specifies zero ghost atoms. The last zero indicates a rebuilt list.

```{literalinclude} ../../examples/deployment/native/infer_water_nlist.cpp
---
language: cpp
start-at: int centers
end-at: dp.compute
dedent: 2
---
```

Include every candidate within the cutoff, even beyond a bounded model's [neighbor limit `sel`](../model/selection/neighbors.md). For an ensemble, use its largest cutoff, returned by `cutoff()`. For interactions across a periodic boundary, supply the required image atoms as ghosts after the owned atoms and map them to their owners.

Allocate per-atom outputs for all input rows, including ghosts. Complete single-domain graphs fold periodic images onto their owners. For bounded or distributed graphs, add any retained ghost forces, magnetic forces and atomic virials to the owners exactly once.

For atomic parameters, the `.pt2` runtime expects one row per owned atom. Native C++ clients can query `is_aparam_nall()`. In C, use `DP_DeepPotIsAParamNAll` or `DP_DeepSpinIsAParamNAll`. Include ghost rows only for a true result. The header-only wrapper checks the array length internally.

Keep the borrowed arrays alive. Use `ago=0` when membership or indexing changes. If the number of center rows or a pointer passed to the constructor changes, recreate the list and restore its mask and mapping.

For distributed frames, set the charge and multiplicity before calling `requires_global_natoms()`. If required, call `set_global_natoms()` on every rank with the global number of mapped physical atoms, excluding ghosts and virtual sites. Pass zero to restore per-frame counting. In C, call `DP_DeepBaseModelRequiresGlobalNatoms` and `DP_DeepBaseModelSetGlobalNatoms` on the borrowed view from `DP_DeepPotGetBase` or `DP_DeepSpinGetBase`.

## Model runtime

An application links against the corresponding SDK target. The SDK loads the model runtime when opening the first model. On Linux, use `libdeepmd_runtime.so` and `libdeepmd_op_pt.so` from the same build as the SDK. The client can link without an explicit PyTorch dependency.

Native installations normally place the libraries together under `lib`. Python wheels with native clients use `deepmd/lib`. For a separate runtime, set {envvar}`DP_BACKEND_PLUGIN_PATH` to its directory. Set {envvar}`DP_PLUGIN_PATH` to the full paths of additional operator libraries. When using Python and the SDK in one process, load the operators from the same installation.

To check which SDK the application loaded, call `deepmd::get_summary("")`, `deepmd::hpp::get_summary("")` or `DP_GetSummary("")` and look for `SDK library path` in the summary. In C, check the returned pointer for `NULL` and release the text with `DP_DeleteChar`.

## Manage GPU buffers

For a compact graph, include halo nodes in the node count. In C++, `deepmd::canonical_index_width(node_count)` from `deepmd/canonical_graph.h` selects the minimum width for signed source indices. Use 64-bit indices above $2^{31}$ nodes. For graph replay with padding, `deepmd::CanonicalNodeBucket::update(count, limit)` returns a reusable row count between the actual count and the supplied limit. Keep the physical atom count separate.

The device interfaces `DP_DPA4ComputeCanonicalGraphGPU2` and `DP_DPA4SpinComputeCanonicalGraphGPU2` accept a CUDA stream. With `NULL`, the call waits for the current stream before returning. With a caller-supplied stream, evaluation may continue after the call returns. Keep the model and all borrowed buffers alive until the work completes.

Serialize each host call and its status check across all views of a handle, including copies of the header-only wrapper. Use separate handles for concurrent host calls. GPU work on one handle executes in submission order across streams. Updating the charge and spin condition waits for that model's earlier work. See the [native API](../native.rst) for graph layout, halo exchange and buffer requirements.

## Query the loaded model

For models that support graph subdivision, `DeepPot::canonical_slab()` or `DP_DeepPotGetCanonicalSlab` returns the subdivision plan. A zero `hops` value means subdivision is unavailable. Otherwise include `hops` neighbor shells around each owned node. Estimate workspace in bytes as `fixed_bytes + node_bytes * node_count`, counting replicated nodes and budgeting separately for caller-owned graph buffers.

For a virtual-spin model, `DeepSpin::virtual_scale()` returns displacement multipliers in type-map order. The C function `DP_DeepSpinGetVirtualScale` returns a borrowed array of `DP_DeepSpinGetNumbTypes` values, valid until the model is destroyed. For native spin, the C++ vector is empty and the C function returns `NULL`.

## Dipoles and polarizabilities

Use `deepmd::DeepTensor` or `deepmd::hpp::DeepTensor` with a [dipole or polarizability model](../model/outputs/tensor.md) frozen to `.pt2`. Choose a model without spin, frame parameters or atomic parameters.

For one frame of $N$ sites, call `compute(global, atomic, coord, atype, box)`. Use an empty `box` for a nonperiodic system. The output width $D$ is 3 for a dipole and 9 for a polarizability matrix. Arrays are flat in row-major order.

| Output        | Shape       | Meaning                                                  |
| ------------- | ----------- | -------------------------------------------------------- |
| `global`      | `(D,)`      | Frame tensor                                             |
| `atomic`      | `(N, D)`    | Site contributions                                       |
| `force`       | `(D, N, 3)` | Negative coordinate derivatives of each tensor component |
| `virial`      | `(D, 9)`    | Negative deformation derivatives                         |
| `atom_virial` | `(D, N, 9)` | Site contributions to the deformation response           |

For differentiable models, call `compute(global, force, virial, atomic, atom_virial, coord, atype, box)` for all five outputs. With an external list, append `nghost` and the `InputNlist`. Atomic tensors are zero for excluded atoms and for the last `nghost` sites. Return derivative contributions on ghost sites to the owners by reverse communication.

For message-passing tensor models with an external neighbor list, use one MPI rank. Full-neighborhood message passing also requires a complete frame with no retained ghosts. Alternatively, pass the complete frame and let the model build its own list. The LAMMPS `deeptensor/atom` compute always uses the host's list.

In C, open the model with `DP_NewDeepTensor`. Use `DP_DeepTensorComputeTensor` for atomic tensors or `DP_DeepTensorCompute` for global values and optional derivatives. Supply the output buffers other than the atomic array yourself. Pass `NULL` for unwanted outputs.

Check `DP_DeepTensorCheckOK` before reading the outputs and release the message with `DP_DeleteChar`. The library allocates the atomic array and returns its element count in `size`. Free the array with `DP_DeleteDouble`, or with `DP_DeleteFloat` for functions ending in `f`. Close the model with `DP_DeleteDeepTensor`.
