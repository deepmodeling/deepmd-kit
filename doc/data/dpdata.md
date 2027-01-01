# Convert a labeled calculation with dpdata

Use [dpdata](https://github.com/deepmodeling/dpdata) to read a reference
calculation. A `LabeledSystem` retains labels such as energy and forces
along with the geometry. Select the reader for the code that produced
your data.

## Inspect one VASP frame

```{include} ../../examples/training/conversion/README.md
---
start-after: '# Convert a VASP calculation'
---
```

```{literalinclude} ../../examples/training/conversion/convert.py
---
language: python
start-at: from pathlib
---
```

If the counts change order, compare `type_map.raw` with the order after
`-t`. If the minimum distance is implausible, check coordinate units,
duplicate atoms and the cell before training.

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
