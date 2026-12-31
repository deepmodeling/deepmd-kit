# Evaluate one water molecule in C and C++

Use the CPU `model.pt2` from the [DPA4C quickstart](../../quickstart/README.md).
Run from the directory containing `model.pt2` and `deployment/`, either the
extracted `water/` or a copy of `examples/`. The programs accept a model
path or open `model.pt2` by default. The model must use the type map
`["O", "H"]` and take no additional inputs.

Use CMake 3.25.2 or later and compilers that support C99 and C++11.
Follow `dp skills read deepmd-install references/native.md` to set `deepmd_root`
to the installation prefix and make the runtime libraries available.
Both the standalone C package and the full SDK support these three clients.

<!-- native-build -->

```bash
cmake -S deployment/native -B native-build -DCMAKE_PREFIX_PATH="$deepmd_root" &&
cmake --build native-build &&
./native-build/infer_water_c model.pt2 &&
./native-build/infer_water_hpp model.pt2 &&
./native-build/infer_water_nlist model.pt2
```

<!-- /native-build -->

With the full SDK, the build also produces a client linked to the native
C++ library.

<!-- native-cpp -->

```bash
./native-build/infer_water_cc model.pt2
```

<!-- /native-cpp -->

To run [the same calculation in Node.js](predict.cjs), follow
`dp skills read deepmd-simulation references/nodejs.md`.

All four native programs use [the same coordinates and cell](water.h).
The molecule is ordered H, O, H, so the type indices are 1, 0, 1. Compare
the total energy in eV, three force vectors in eV/Å and three rows of the
virial in eV.
With the DPA4C quickstart model on CPU, expect an energy near −465.664 eV
and a first force vector near `[0.07158, 0.19909, 0]` eV/Å.

[The neighbor-list example](infer_water_nlist.cpp) supplies both neighbors
of each atom. The closest periodic image is about 8.85 Å away in this
10 Å cube, beyond the model's 6 Å cutoff. Rebuild the list and include
any required images when changing the geometry or cutoff.
