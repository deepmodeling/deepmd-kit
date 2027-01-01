# Train and evaluate DPA4.5 from LMDB

Run from `examples/`. [The Nano input](input.json) uses
`datasets/water/lmdb/train.lmdb` for fitting and
`datasets/water/lmdb/validation.lmdb` for validation. Each path names
the directory containing `data.mdb`. Every frame contains a cell, 64
oxygen and 128 hydrogen atoms, a total energy in eV and forces in eV/Å.
The type map is O, H.

<!-- lmdb -->

```bash
dp train training/lmdb/input.json -o lmdb.out.json &&
dp test -m lmdb/model.ckpt-2.pt -s datasets/water/lmdb/validation.lmdb -n 0
```

<!-- /lmdb -->

Check `lmdb.out` for training and validation errors at steps 1 and 2.
The test reads all 20 validation frames and reports energy and force errors.

The training database contains all 80 frames from `datasets/water/train/0`.
This run uses one frame per update for two updates. The validation database
contains the first 20 frames from `datasets/water/train/2`. If you trained
on that NumPy system, use `datasets/water/validation` for a separate
check. To assess generalization, reserve independent trajectories.
