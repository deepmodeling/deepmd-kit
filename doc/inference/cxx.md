# Predict with C and C++

Use a [compiled model](../freeze/freeze.md) for the deployment device and the [native SDK](../install/install-from-source.md). The examples below use `model.pt2` from the {ref}`water example <water-example>`. They evaluate one H–O–H molecule in a periodic 10 Å cube. The [Python example](python.md) uses the entire 192-atom training frame, so its total energy differs.

## Build and run the examples

Set `deepmd_root` to the SDK installation prefix. Run from `examples/` in a copy of the source tree, with `model.pt2` in that directory. If you trained in the extracted `water` directory, copy the package to `examples/` first. The native client sources are in `deployment/native/`.

```sh
cmake -S deployment/native -B native-build -DCMAKE_PREFIX_PATH="$deepmd_root"
cmake --build native-build
./native-build/infer_water_c model.pt2
./native-build/infer_water_hpp model.pt2
./native-build/infer_water_nlist model.pt2
```

The full SDK also builds the native C++ client.

```sh
./native-build/infer_water_cc model.pt2
```

The programs should agree on the total energy in eV, three force vectors in eV/Å and the three rows of the virial in eV. For the DPA4C Nano CPU run, expect approximately −465.664 eV and a force on the first hydrogen near `[0.07158, 0.19909, 0]` eV/Å.

The shared `water.h` supplies coordinates and cell vectors in Å. The model's 6 Å cutoff excludes all periodic images of these three atoms. The type map is O, H, so the H–O–H input order uses indices `1, 0, 1`.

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

Use {cpp:class}`deepmd::hpp::DeepPot` with either the full SDK or the standalone C package. The wrapper resizes output vectors.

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

Keep the lists and their backing arrays alive while the model uses them. Include every candidate within the cutoff, even when their count exceeds a bounded model's `sel`. For model deviation, build the shared list using the ensemble's `cutoff()`, which returns the largest cutoff among its members. For interactions across a periodic boundary, supply the required image atoms as ghosts after the owned atoms and map them to their owners. Mark the list as rebuilt when its membership or indexing changes.

## Model runtime

An application links against the corresponding SDK target. The SDK loads the model runtime when opening the first model. On Linux, use `libdeepmd_runtime.so` and `libdeepmd_op_pt.so` from the same build as the SDK. The client can link without an explicit PyTorch dependency.

The SDK searches for the runtime in order.

1. Directories in {envvar}`DP_BACKEND_PLUGIN_PATH`, separated by `:` on Unix or `;` on Windows.
1. The directory containing `libdeepmd_cc`.
1. The platform's dynamic library search path.

Native installations normally place the libraries together under `lib`. Python wheels with native clients use `deepmd/lib`. For a separate runtime installation, set {envvar}`DP_BACKEND_PLUGIN_PATH` to its directory before starting the application. Use {envvar}`DP_PLUGIN_PATH` for additional operator libraries. When using Python and the SDK in one process, load the operators from the same installation.

## Manage GPU buffers

The device interfaces `DP_DPA4ComputeCanonicalGraphGPU2` and `DP_DPA4SpinComputeCanonicalGraphGPU2` accept a CUDA stream. With `NULL`, the call waits for the current stream before returning. With a caller-supplied stream, evaluation may continue after the call returns. Keep the model and all borrowed buffers alive until the work completes.

Calls on one model execute in call order even across streams. Updating the charge and spin condition waits for that model's earlier work. See the [native API](../native.rst) for graph layout, halo exchange and buffer requirements.

## Query the loaded model

For models that support graph subdivision, `DeepPot::canonical_slab()` or `DP_DeepPotGetCanonicalSlab` returns the subdivision plan. A zero `hops` value means subdivision is unavailable. Otherwise include `hops` neighbor shells around each owned node. Estimate workspace in bytes as `fixed_bytes + node_bytes * node_count`, counting replicated nodes and budgeting separately for caller-owned graph buffers.

For a virtual-spin model, `DeepSpin::virtual_scale()` returns displacement multipliers in type-map order. The C function `DP_DeepSpinGetVirtualScale` returns a borrowed array of `DP_DeepSpinGetNumbTypes` values, valid until the model is destroyed. For native spin, the C++ vector is empty and the C function returns `NULL`.

## Dipoles and polarizabilities

Use `deepmd::DeepTensor` or `deepmd::hpp::DeepTensor` with a [dipole or polarizability model](../model/train-fitting-tensor.md) frozen to `.pt2`. Choose a model without spin, frame parameters or atomic parameters.

For one frame of $N$ sites, call `compute(global, atomic, coord, atype, box)`. Use an empty `box` for a nonperiodic system. The output width $D$ is 3 for a dipole and 9 for a polarizability matrix. Arrays are flat in row-major order.

| Output        | Shape       | Meaning                                                  |
| ------------- | ----------- | -------------------------------------------------------- |
| `global`      | `(D,)`      | Frame tensor                                             |
| `atomic`      | `(N, D)`    | Site contributions                                       |
| `force`       | `(D, N, 3)` | Negative coordinate derivatives of each tensor component |
| `virial`      | `(D, 9)`    | Negative deformation derivatives                         |
| `atom_virial` | `(D, N, 9)` | Site contributions to the deformation response           |

For differentiable models, call `compute(global, force, virial, atomic, atom_virial, coord, atype, box)` for all five outputs. With an external list, append `nghost` and the `InputNlist`. Atomic tensors are zero for excluded atoms and for the last `nghost` sites. Return derivative contributions on ghost sites to the owners by reverse communication.

In C, open the model with `DP_NewDeepTensor` and use `DP_DeepTensorComputeTensor` for atomic tensors or `DP_DeepTensorCompute` for global values and optional derivatives. Pass `NULL` for unwanted outputs. The library allocates the atomic tensor array. Supply the other buffers yourself. Check `DP_DeepTensorCheckOK` before reading outputs and free the message with `DP_DeleteChar`. Release the atomic array with `DP_DeleteDouble` or, for functions ending in `f`, `DP_DeleteFloat`. Close the model with `DP_DeleteDeepTensor`.
