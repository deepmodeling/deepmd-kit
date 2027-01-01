# Convert a VASP calculation

Run from `examples/` with [dpdata](https://github.com/deepmodeling/dpdata)
and h5py installed. Use a fresh directory for the outputs. The script stops
if `converted/` already exists.

```sh
python training/conversion/convert.py &&
dp neighbor-stat -s converted/water -r 3 -t O H &&
dp neighbor-stat -s 'converted/water.hdf5#/H2O' -r 3 -t O H
```

[The script](convert.py) reads one periodic frame from
`datasets/vasp/OUTCAR` and checks the atom names, types, coordinates,
cell, energy, forces and virial after reading back each copy. The frame
contains two oxygen and four hydrogen atoms. Both `dp neighbor-stat`
runs should report a minimum distance near 1.0065 Å and maximum counts
of 1 O and 2 H within 3 Å.

Use either path in `training.training_data.systems`. This single frame
checks the conversion. Collect independent configurations for fitting and
validation.
