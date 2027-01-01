---
name: deepmd-data
description: Prepare DeePMD NPY and LMDB systems. Import calculations with dpdata. Convert HDF5 and external LMDB datasets. Check units, atom order, missing labels, mixed compositions, nopbc and per-frame charge_spin.
license: LGPL-3.0-or-later
---

# Prepare labeled structures for DeePMD-kit

Start with one frame you can check against the original calculation. Keep a record of its element order, boundary conditions, electronic state, units and labels. Preserve distinct states at identical coordinates.

## Choose a layout

Use one ordinary NumPy (NPY) system per ordered atom list and boundary condition. For periodic frames, include `box.npy` in every set. For isolated frames, put an empty `nopbc` beside `type.raw` and omit `box.npy`. For variable compositions, use several systems, a mixed-type array with padding, or LMDB records of different lengths.

For a charge-conditioned model, supply `[total charge in e, spin multiplicity]` for each frame. Store the pairs in `charge_spin.npy` in each NPY `set.*` directory or in the `charge_spin` field of each LMDB record. DPA4.5 Nano assumes a neutral singlet when this input is missing. The molecule guide shows how to require explicit states and verify their effect.

```sh
dp skills read deepmd-data references/arrays.md
dp skills read deepmd-data references/conversion.md
dp skills read deepmd-data references/molecules.md
dp skills read deepmd-data references/lmdb.md
```

The array guide covers NPY, mixed frames and importing raw calculations with dpdata. The conversion guide shows how to extract HDF5 systems and decode external LMDB records. The molecule guide trains and tests DPA4.5 or DPA4C on four electronic states. The LMDB guide writes a database and checks predictions against NPY.

## Check a periodic system

In a new working directory, copy the packaged example and run from `water/`.

```sh
export DEVICE=cpu
dp skills example water &&
cd water &&
dp neighbor-stat -s datasets/water/tiny -r 3 -t O H
```

The two frames each contain 64 O and 128 H atoms. Expect a minimum separation near 0.91526 Å and maximum counts of 5 O and 9 H neighbors within 3 Å. For your own system, choose the model cutoff and list elements in model order after `-t`. Investigate unexpected distances or counts before training. Check length units, repeated atoms, cell vectors and boundary markers. Neighbor counts alone cannot check the forces or electronic states.

## Split by physical origin

Reserve separate trajectories, structures or conformer families for validation and final testing. Keep all states of a repeated geometry in one partition when testing generalization to unseen structures. If only one trajectory is available, use separated time blocks and allow for correlation between neighboring frames.

Write each partition to a different path. `set.000` and `set.001` inside one system are storage blocks of the same partition. Paths are relative to the directory where you run `dp train`. A parent directory can include systems recursively, so point each split only at its own data.

For two labeled partitions, put these entries inside `training`.

```json
{
  "training_data": {
    "systems": [
      "data/train"
    ],
    "batch_size": 1
  },
  "validation_data": {
    "systems": [
      "data/valid"
    ],
    "batch_size": 1
  }
}
```

Check the reported system paths, atom counts and periodicity on the first run. Keep `data/test` out of both entries. Evaluate it after model selection with `dp test -m model.ckpt-2.pt -s data/test -n 0`, substituting the chosen checkpoint. Confirm the frame count and the presence of each expected metric.

```sh
dp skills read deepmd-model
dp skills read deepmd-train
dp skills read deepmd-python-inference
```
