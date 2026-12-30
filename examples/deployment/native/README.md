# Evaluate one water molecule in C and C++

Run from `examples/` with the CPU `model.pt2` from the
[DPA4C quickstart](../../quickstart/README.md). The programs accept a model
path or use `model.pt2` in the working directory. The model must use the
type map `["O", "H"]` and take no additional inputs.

Set `deepmd_root` to the installation prefix of the SDK or standalone C
package and make its runtime libraries available.

```sh
cmake -S deployment/native -B native-build -DCMAKE_PREFIX_PATH="$deepmd_root"
cmake --build native-build
./native-build/infer_water_c model.pt2
./native-build/infer_water_hpp model.pt2
./native-build/infer_water_nlist model.pt2
```

The full SDK also includes the native C++ library.

```sh
./native-build/infer_water_cc model.pt2
```

All four programs use [the same coordinates and cell](water.h). The molecule
is ordered H, O, H, so the type indices are 1, 0, 1. Compare the total energy
in eV, three force vectors in eV/Å and three rows of the virial in eV.
With the DPA4C quickstart model on CPU, expect an energy near −465.664 eV
and a first force vector near `[0.07158, 0.19909, 0]` eV/Å.

[The neighbor-list example](infer_water_nlist.cpp) supplies both neighbors
of each atom. The nearest periodic image lies beyond the 6 Å cutoff in
this 10 Å cube. Rebuild the list and include any required images when
changing the geometry or cutoff.
