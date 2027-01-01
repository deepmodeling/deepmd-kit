# Convert a VASP calculation

Run from a fresh copy of `examples/` with DeePMD-kit and dpdata installed.
The script stops if `converted/` already exists.

```sh
python training/conversion/convert.py &&
dp neighbor-stat -s converted/water -r 3 -t O H
```

The script reads one periodic frame from `datasets/vasp/OUTCAR` and writes
a DeePMD NPY system to `converted/water`. It reads back the element table,
atom types, coordinates, cell, energy, forces and virial and checks them
against the original frame. Expect two oxygen and four hydrogen atoms.
The minimum distance should be near 1.0065 Å, with at most 1 O and 2 H
neighbors within 3 Å.

Use `converted/water` in `training.training_data.systems`. This single
frame checks the conversion. Collect independent configurations for
fitting and validation.
