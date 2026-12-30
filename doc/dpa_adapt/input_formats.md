# Prepare structures and property labels

## Use DeePMD systems

Pass system directories or quoted globs. For example, `'datasets/qm9/gap/train/*'`
selects the five training systems in `examples/`. A parent
directory containing multiple systems needs the wildcard. Check the
structures before fitting.

```sh
dpa-adapt data validate --data 'datasets/qm9/gap/train/*' 'datasets/qm9/gap/test/*'
```

The check reports nonfinite values, inconsistent frame counts, singular
periodic cells and unusually large energies or forces. `--strict` also
treats warnings as failures. Check custom label units and atom order
against the calculation that produced the data.

| File                          | Meaning                                                                                                  |
| ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| `type_map.raw` and `type.raw` | Element symbols in local index order and one zero-based index per atom                                   |
| `set.*/coord.npy`             | Cartesian coordinates in Å with one row per frame                                                        |
| `set.*/box.npy`               | Three cell vectors per frame in Å, flattened to nine columns. A `nopbc` file identifies isolated systems |
| `set.*/real_atom_types.npy`   | Per-frame types for mixed systems, including `-1` for virtual sites                                      |
| `set.*/gap.npy`               | Example label, one value per frame in eV. Select it with `--target-key gap`                              |

A scalar label has shape `(n_frames,)` or `(n_frames, 1)`. A vector label
has shape `(n_frames, task_dim)`. Store labels alongside the coordinates
of the same set and in the same order. Multiple scalar labels can be
fitted together with `--target-key homo,lumo` for `frozen_sklearn`.
The prediction columns follow the requested order.

To attach labels to existing data, work on a copy. The following example
uses the supplied training array in sorted system order. The command
replaces a file with the same label name.

```sh
cp -R datasets/qm9/gap/train labeled
dpa-adapt data attach-labels --data labeled --head gap --values datasets/qm9/gap/train_labels.npy
```

Each destination must have one `set.*` directory. For one system the first
axis indexes frames. For a parent directory it indexes sorted systems.
Use `(n_systems, n_frames, task_dim)` for multiple vector-valued frames
per system.

## Supply conditions

Use each checkpoint's declared inputs. `charge_spin.npy` has two columns,
charge and spin multiplicity. `fparam.npy` contains one row of frame
parameters per frame. `aparam.npy` contains per-atom parameters in coordinate
order. An omitted optional input uses the model default for that set.
An explicit zero supplies a measured value.

To include context such as temperature in the downstream fit, set
`--fparam-dim` to the column count of `set.*/fparam.npy`. Supply the same
columns, units and order for training and prediction. Scikit-learn fits
standardize them using the training systems. A neural property model
passes them to the fitting network. For joint energy training a positive
width must equal the source fitting network's `numb_fparam`.

## Convert external data

Use `data convert` with a structure format supported by dpdata. For
example, choose `--fmt vasp/poscar` for a POSCAR. A quoted input glob
such as `'calcs/**/OUTCAR'` with `--fmt vasp/outcar` writes one system per
file and a `manifest.json` listing successful and skipped inputs. Use
`--strict` to stop on a failed conversion.

For molecules, provide a CSV with one SMILES string and one scalar target
per row. RDKit generates the three-dimensional structures. This example
uses illustrative labels in eV. Replace them with measured or computed
values before fitting.

```sh
printf 'SMILES,gap\nCCO,1.5\nCN,2.0\n' > molecules.csv
dpa-adapt data convert --input molecules.csv --output molecules \
    --fmt smiles --property-col gap --split-seed 42 --conformer-seed 42
dpa-adapt data validate --data 'molecules/train/*' 'molecules/valid/*'
```

The converter writes `gap.npy` and the original zero-based row indices in
`stru_id.npy`. Review the counts of failed, overlapping and zero-coordinate
structures before using the split. At least two usable molecules are
required. To use existing coordinates, supply `--mol-dir` and a template
such as `--mol-template 'id{row}.xyz'`. The row number excludes the header.
Use a fresh output directory. `--overwrite` removes an existing molecular
output directory.
