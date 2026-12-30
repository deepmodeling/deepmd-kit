# Train and evaluate DPA4.5 from LMDB

Run from `examples/`. [The Nano input](input.json) uses
`datasets/water/lmdb/train.lmdb` for fitting and
`datasets/water/lmdb/validation.lmdb` for validation. Each path names
the directory containing `data.mdb`. Every frame contains a cell, 64
oxygen and 128 hydrogen atoms, a total energy in eV and forces in eV/Å.
The type map is O, H.

```sh
dp train training/lmdb/input.json -o lmdb.out.json
dp test -m lmdb/model.ckpt-2.pt -s datasets/water/lmdb/validation.lmdb -n 0
```

Check `lmdb.out` for training and validation errors at steps 1 and 2.
The test reads all 20 validation frames and reports energy and force errors.

These databases demonstrate data loading. Training uses all 80 frames of
`datasets/water/train/0`. The validation database contains the first 20
frames of `datasets/water/train/2`. Keep this overlap in mind when combining
datasets. Use `datasets/water/validation` for a separate check of models
trained on the full NumPy training set.
