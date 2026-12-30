# Convert a labeled calculation with dpdata

Use [dpdata](https://github.com/deepmodeling/dpdata) to read a reference
calculation. A `LabeledSystem` retains labels such as energy and forces
along with the geometry. Select the reader for the code that produced
your data.

## Inspect one VASP frame

Install dpdata in the environment where you run DeePMD-kit. From the root
of a fresh source checkout, convert `examples/datasets/vasp/OUTCAR`.

```sh
python -m pip install dpdata
cd examples
python training/conversion/convert.py
```

The script writes the same frame to a NumPy directory and an HDF5 group.
It reads back both systems and checks their element tables, atom order,
geometry and labels against the VASP calculation. Each output should report
one frame with six atoms. Choose a fresh destination for another conversion.

```{literalinclude} ../../examples/training/conversion/convert.py
---
language: python
start-at: from pathlib
---
```

From the same directory, check that DeePMD-kit sees the same neighbors
within 3 Å in both systems. Quote the HDF5 path to keep the group name
with the file.

```sh
dp neighbor-stat -s converted/water -r 3 -t O H
dp neighbor-stat -s 'converted/water.hdf5#/H2O' -r 3 -t O H
```

Expect a minimum distance of about 1.0065 Å and maximum neighbor counts
of 1 O and 2 H. If the counts change order, compare `type_map.raw` with the
order after `-t`. If the minimum distance is implausible, check coordinate
units, duplicate atoms and the cell before training.

## Split a trajectory

Collect enough configurations to cover the conditions in which you will use
the model. Reserve independent trajectories for validation. If only one
trajectory is available, split it into contiguous blocks and leave a gap
long enough to reduce correlation between the training and validation
frames. Randomly assigning adjacent frames to different sets can make the
error look too small.

Convert each partition to its own [system](system.md). Set
`training.training_data.systems` and `training.validation_data.systems`
to the corresponding paths. The `set_size` argument of
`system.to("deepmd/npy", path, set_size=2000)` limits the number of frames
in each on-disk set. Splitting one system into sets alone does not create
an independent validation sample. Check [storage and paths](data-conv.md)
before [starting training](../train/training.md).
