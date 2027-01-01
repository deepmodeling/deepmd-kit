# Evaluate one water molecule in C and C++

Start in the `water/` directory from the [DPA4C quickstart](../../quickstart/README.md),
or in a copy of `examples/`. Use the CPU program `model.pt2` frozen from
`model.ckpt-2.pt`. Check the deployment description with
`dp show model.pt2 deployment`. Each example expects a periodic CPU entry
that accepts double-precision coordinates and cell vectors and provides
energy, forces and virial together. For the first two clients the entry
layout is `padded`, so the program builds its own neighbor list.

## Build against an installed SDK

Follow `dp skills read deepmd-install references/native.md` to install the SDK
and make the matching LibTorch libraries available. Set `SDK` to the
absolute installation prefix. Use CMake 3.25.2 or newer, a C99 compiler
and a C++17 compiler for the C++ examples. All clients link to
`DeePMD::c` and can run without Python.

```sh
cmake -S deployment/native -B native-build -DCMAKE_PREFIX_PATH="$SDK" &&
cmake --build native-build &&
./native-build/infer_water_c model.pt2
```

With a C++ compiler, the same build also produces two C++ clients.
Run the whole-frame example on the same program.

```sh
./native-build/infer_water_hpp model.pt2
```

After changing SDKs, start with a fresh build directory so that the headers
and expected library build ID match the library loaded at runtime.

## Read the results

[The shared input](water.h) places H–O–H in a periodic 10 Å cube. The
program's type map is `["O", "H"]`, so the indices are `[1, 0, 1]`.
Expect one total energy in eV, three force vectors in input order in
eV/Å and three virial rows in eV. The virial's first index is the force
component. This single molecule differs from the 192-atom training frames.

[The C client](infer_water.c) checks each status, waits for the result
before reading it and retrieves the requested outputs by name. Keep input
arrays unchanged until the wait completes. Values and validity masks are
borrowed from the result until `dp_release`. [The C++ client](infer_water_hpp.cpp)
uses `Session::evaluate` to submit and wait. It closes the session before
reading the result. The C++ objects release their handles on scope exit.

## Supply candidate neighbors

[The neighbor-list client](infer_water_nlist.cpp) requires a program with
a periodic CPU `candidates` entry for the same weights. Use `model.pt2` if
it declares that entry. If it only declares `padded` entries, supply a
separate program such as `neighbors.pt2`. The ordinary quickstart freeze
provides whole-frame entries.

```sh
./native-build/infer_water_nlist neighbors.pt2
```

Each row contains the other two atoms in the input frame. The four offsets
`[0, 2, 4, 6]` delimit these rows in the source index array. All six image
shifts are zero. Keep the arrays alive through the wait. The program selects
the contributing neighbors from the candidates.

This list is specific to the coordinates in `water.h` and a cutoff of at
most 6 Å. The nearest periodic image is a hydrogen about 8.85 Å from the
other hydrogen. At a cutoff of 9 Å, this list would miss that pair.
Rebuild the list for different coordinates, cells or cutoffs and include
all required periodic images.

## Compare with the source checkpoint

Run this check in the same directory with the Python installation used
for training. It compares all 19 components with the source prediction.
The absolute tolerances here apply to the single-precision CPU quickstart.
Keep only the clients you built. To include the external list, add
`"infer_water_nlist": "neighbors.pt2"` to `clients`.

```python
import subprocess

import numpy as np
from deepmd import infer
from deepmd.structures import AtomicFrames

frames = AtomicFrames(
    positions=np.array([[[5.9572, 5, 5], [5, 5, 5], [4.76, 5.927, 5]]]),
    atom_types=np.array([1, 0, 1]),
    type_map=("O", "H"),
    pbc=True,
    cell=10 * np.eye(3)[None],
)
tolerances = {"energy": 1e-4, "force": 1e-5, "virial": 1e-4}
with infer.open_session("model.ckpt-2.pt", device="cpu") as session:
    reference = session.predict(frames, outputs=tuple(tolerances))

clients = {"infer_water_c": "model.pt2", "infer_water_hpp": "model.pt2"}
for client, path in clients.items():
    text = subprocess.check_output([f"./native-build/{client}", path], text=True)
    rows = {key: values for key, unit, *values in map(str.split, text.splitlines())}
    for name, atol in tolerances.items():
        if name == "energy":
            actual = np.array(rows[name], dtype=float)
            expected = reference[name]
        else:
            actual = np.array([rows[f"{name}[{i}]"] for i in range(3)], dtype=float)
            expected = reference[name][0]
        np.testing.assert_array_equal(reference.valid(name), True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)
        print(client, name, np.max(np.abs(actual - expected)))
```
