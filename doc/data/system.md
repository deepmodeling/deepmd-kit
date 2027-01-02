# Check a system before training

Start from one frame whose atom types, simulation cell and reference values
you know. Compare those values with the files that will enter training.
A standard system stores the same ordered list of atom types for every frame.
Use separate systems for different atom counts or a [mixed type](#mixed-type)
layout for variable compositions.

## Atom types and boundaries

In a NumPy directory, `type.raw` contains one zero-based integer per atom.
For example, `0 1 1` with `O H` in `type_map.raw` describes one oxygen followed
by two hydrogens. Keep this order in coordinates, forces and every other
atomic array. If the model's `type_map` is `["H", "O"]`, the reader uses the
names to map those atoms to `1 0 0`. Keep the complete source table in
`type_map.raw`, including entries unused by this system. The model must
cover the elements in the selected frames.

When `type_map.raw` is absent, `dp test --train-data` and `dp test --valid-data`
use the selected data task's element order if declared. Without a source
or data task table, the integers must already follow the model's order.

For a periodic system, store a nonsingular cell in `box.npy` for every
frame. The three rows give the cell vectors in Å. Use Cartesian coordinates
in Å, including in a tilted cell. For isolated molecules, put an empty
`nopbc` file beside `type.raw` and omit `box.npy`. Store periodic and isolated
frames in separate systems.

## Inputs and labels

A NumPy set contains one array for each field. Let `F` be the frame count
in that set and `N` the atom count per frame. The table gives a common
on-disk shape with the axes after the frame axis flattened in row-major
order. Within a Cartesian vector, store x, y, z consecutively. Within a
matrix, store xx, xy, xz, yx, yy, yz, zx, zy, zz.

| Input             | Shape      | Meaning                                                                     |
| ----------------- | ---------- | --------------------------------------------------------------------------- |
| `coord.npy`       | `(F, 3*N)` | Atomic positions in Å, required                                             |
| `box.npy`         | `(F, 9)`   | Cell vectors in Å, required for periodic frames                             |
| `fparam.npy`      | `(F, P)`   | `P = numb_fparam` model inputs per frame                                    |
| `aparam.npy`      | `(F, N*A)` | `A = numb_aparam` inputs per atom, with the parameter index varying fastest |
| `charge_spin.npy` | `(F, 2)`   | Total charge in elementary charge units, followed by spin multiplicity      |
| `numb_copy.npy`   | `(F,)`     | Optional nonnegative integer copy count per frame, default 1                |

NPY training and full validation apply `numb_copy` before selecting
frames. With `[2, 0]`, the first frame appears twice and the second is
omitted. Independent `dp test` visits both stored frames once in their
original order. Omit `numb_copy` for equal weighting in full validation.

For [charge and spin conditioning](../model/outputs/spin.md#frame-charge-and-spin-multiplicity),
check the row for each frame against the electronic state of its labels.
If `charge_spin.npy` is missing, the [DPA4.5 presets](../model/representations/dpa4.md#frame-state-and-energy-reference)
use a neutral singlet even for charged or open-shell molecules.

Keep the units of any extra parameters consistent between training and
prediction. For example, `examples/training/parameters` uses the electronic temperature
multiplied by the Boltzmann constant in eV. Each 100-frame set represents
this quantity with 100 scalars in the frame model or a `(100, 54)` array
in the atomic model.

| Energy-model label | Shape        | Meaning                                                                                                  |
| ------------------ | ------------ | -------------------------------------------------------------------------------------------------------- |
| `energy.npy`       | `(F,)`       | Total energy per frame in eV                                                                             |
| `force.npy`        | `(F, 3*N)`   | Negative coordinate derivatives in eV/Å                                                                  |
| `virial.npy`       | `(F, 9)`     | Total virial in eV                                                                                       |
| `atom_ener.npy`    | `(F, N)`     | Atomic energies in eV                                                                                    |
| `atom_pref.npy`    | `(F, N)`     | One weight per atom for the weighted force term                                                          |
| `drdq.npy`         | `(F, 3*N*Q)` | Coordinate derivatives with respect to `Q` generalized coordinates, in Å per generalized coordinate unit |
| `hessian.npy`      | `(F, 9*N*N)` | Full energy Hessian in eV/Å², with both Cartesian axes in the same atom order                            |

Choose labels to match the [energy loss](../model/outputs/energy.md).
Keep the frame order identical in every array. A zero label is a measured
value. For optional labels missing from some frames, group the frames by
available fields into separate sets and omit the missing arrays, or use
[LMDB](#lmdb-datasets) with per-frame availability. Check the requirements
for [Hessian supervision](../model/outputs/hessian.md) and
[spin models](../model/outputs/spin.md) before omitting their labels.

Other targets have their own units, output axes and selection rules. See
[dipoles and polarizabilities](../model/outputs/tensor.md),
[properties](../model/outputs/property.md),
[density of states](../model/outputs/dos.md),
[grid densities](../model/outputs/density.md) and
[electron populations](../model/outputs/population.md).

For an atomic label with two spellings, each set uses `atom_x.npy` first
and `atomic_x.npy` if the first file is absent. A name declared for
another quantity keeps its literal meaning. For example, a frame property
named `atomic_volume` cannot supply the atomic label `atom_volume`.

## Mixed type

Use a descriptor that accepts different atom types across frames, such as
[DPA4.5](../model/representations/dpa4.md), [DPA-1](../model/representations/dpa1.md),
[DPA-2](../model/representations/dpa2.md) or [DPA-3](../model/representations/dpa3.md). For a system with
`N` slots per frame, write
`N` zeros in `type.raw` and list all type names in `type_map.raw`. Put a
`real_atom_types.npy` array of shape `(F, N)` in every set. Each row gives
the type indices for the atoms in that frame, in coordinate order.

For example, with names `O H`, the rows `[0, 1, 1]` and `[1, 1, -1]` store
water and a hydrogen molecule in three slots. The `-1` slot is padding.
Use zeros in its coordinates and atomic labels. Only real atoms contribute
to the energy and force errors. A force loss averaged over all real force
components gives a frame with more atoms proportionally more weight.

In each training or validation group, NPY systems must
either all use `real_atom_types.npy` in every set or all omit it.
To draw four frames in one batch, choosing a system independently for
each frame, set [the batch size](../train/sampling.md#choose-batches)
to `"mixed:4"` as in `examples/training/nonperiodic/input.json`. This works
with either storage layout.

## LMDB datasets

Set `training_data.systems` or `validation_data.systems` to the directory
containing `data.mdb`, for example `datasets/water/lmdb/train.lmdb`.
Each record carries its own atom types and coordinates, so frames can
differ in length.
The example in `examples/training/lmdb` uses two separate databases.
See [storage formats](storage.md#lmdb) for metadata, arrays and missing
labels.
