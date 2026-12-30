# Water inference with the C and C++ APIs

Set `deepmd_root` to the installation prefix of the DeePMD-kit SDK or the
standalone C package. From this directory, build the examples with CMake.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH="$deepmd_root"
cmake --build build
```

Use an energy model with type map `["O", "H"]` and no additional inputs.
To train one from the bundled water data and freeze it for the target device,
run the following commands with DeePMD-kit installed.

```sh
cd ../water/se_e2_a
dp train input.json
dp freeze -c model.ckpt.pt -o ../../infer_water/model.pt2
cd ../../infer_water
```

Each executable accepts a model path and defaults to `model.pt2` in the
working directory. The three atoms are ordered H, O, H. The neighbor-list
example supplies the two neighbors of each atom explicitly.

```sh
./build/infer_water_c model.pt2
./build/infer_water_hpp model.pt2
./build/infer_water_nlist model.pt2
```

The full SDK also provides the native C++ library.

```sh
./build/infer_water_cc model.pt2
```
