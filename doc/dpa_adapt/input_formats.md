# Prepare structures and property labels

## Use DeePMD systems

Run these examples from a fresh copy of `examples/`. For fitting,
prediction and validation, pass a system directory or quote a glob that
matches system directories. For example, `'datasets/qm9/gap/train/*'`
selects five training systems. For `data attach-labels`, pass the parent
directory itself. In Python, `dpa_adapt.load_dataset` expands glob
patterns in strings. Use a `pathlib.Path` for a literal directory name
such as `Path("sys[01]")`.

For fixed-feature commands each directory includes its nested systems.
Requesting both a parent and a child counts the child twice. File paths
in a list resolve relative to the directory where the command starts.

Check the structures before fitting.

```sh
dpa-adapt data validate --data 'datasets/qm9/gap/train/*' 'datasets/qm9/gap/test/*'
```

For validation, keep the same physical columns in
every set of a system. If only some sets have forces, put those sets in
a separate system. Check [model conditions](#supply-conditions) separately.
Fixed descriptors also accept DeePMD LMDB databases. The reader requests
the conditions required by the descriptor, plus measured frame context
only when requested by the regressor.

Validation checks coordinates, atom types, cells and physical labels,
including forces in systems without energies. It checks for nonfinite values
in these fields and in spin and magnetic force arrays. It also reports
inconsistent frame counts, singular periodic cells and unusually large
energies or forces. `--strict` treats warnings as failures.

Even with `--strict`, validation skips custom labels such as `gap.npy`.
Check that file separately for
one finite value per frame, frame order and units. Verify atom order
against the original calculation.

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
Use a distinct name for each scalar. The prediction columns follow the
requested order. Label names are plain file stems without the `.npy`
suffix. Reserve structural fields such as `coord`, `box`, `atype`,
`atom_types`, `grid` and `stru_id` for the data reader. Keep `find_*`
for observation flags. A scalar `type.npy` can coexist with the element
file `type.raw`. In a loaded dpdata system, `energies` refers to
`energy.npy` unless the system has a literal `energies.npy` property.

To attach labels to existing data, work on a copy. The following example
uses the supplied training array in sorted system order. Use `--overwrite`
to replace an existing column explicitly.

```sh
test ! -e labeled && cp -R datasets/qm9/gap/train labeled &&
dpa-adapt data attach-labels --data labeled --head gap_copy --values datasets/qm9/gap/train_labels.npy &&
python - <<'PY'
from pathlib import Path

import numpy as np

values = np.load("datasets/qm9/gap/train_labels.npy")
for system, expected in zip(sorted(Path("labeled").glob("sys_*")), values, strict=True):
    folder = system / "set.000"
    original = Path("datasets/qm9/gap/train") / system.name / "set.000/gap.npy"
    np.testing.assert_array_equal(np.load(folder / "gap_copy.npy").ravel(), np.ravel(expected))
    assert (folder / "gap.npy").read_bytes() == original.read_bytes()
PY
```

For one system the first axis indexes all original frames. The command
splits this array at the coordinate set boundaries. For a parent directory
the first axis indexes sorted systems.
Use `(n_systems, n_frames, task_dim)` for multiple vector-valued frames
per system. For a single system, Python also accepts a tuple of arrays
with one array per coordinate set. Pass multiple targets as an ordered
list of definitions and a matching dictionary of arrays. For example,

```python
import numpy as np
from dpa_adapt import attach_labels

attach_labels(
    "labeled",
    {"property_name": "gap_ev", "task_dim": 1, "unit": "eV"},
    np.load("datasets/qm9/gap/train_labels.npy"),
)
```

The application records declared units in `dpa_adapt.json` in each system.
It rejects inconsistent widths and conflicting declared units before
publishing any selected column. Check units yourself when the input gives
none. The `polar` fitting definition names the `polarizability.npy` column.

## Supply conditions

Use each checkpoint's declared inputs. `charge_spin.npy` has two columns,
charge and spin multiplicity. `fparam.npy` contains one row of frame
parameters per frame. `aparam.npy` contains per-atom parameters in coordinate
order. An omitted optional input uses the model default for that set.
An explicit zero supplies a measured value.

For unnamed elements, pass the data's zero-based element order to
`fit`, `cv` and `extract-descriptors`, for example `--type-map O,H`.
For fixed descriptors, names in the data take precedence over this list.

To include context such as temperature in the downstream fit, set
`--fparam-dim` to the column count of `set.*/fparam.npy` for `fit` and
`cv`. The `extract-descriptors` command returns only the pooled features.
Supply the same columns, units and order for training and prediction.
Scikit-learn fits
standardize them using the training systems. A neural property model
passes them to the fitting network. For joint energy training a positive
width must equal the source fitting network's `numb_fparam`.

## Convert external data

Use `data convert` with a structure format supported by dpdata. For
example, choose `--fmt vasp/poscar` for a POSCAR. A quoted input glob
such as `'calcs/**/OUTCAR'` with `--fmt vasp/outcar` writes one system per
file and a `manifest.json` listing successful and skipped inputs. Files
in one directory must have distinct stems. Use `--strict` to stop before
publishing any system if a conversion or validation check fails.

For a DeePMD system, pass the system directory with `--fmt deepmd/npy`.
Conversion preserves set boundaries, frame order and all `.npy` columns.
With `--type-map`, it maps occupied sites by element name and preserves
virtual sites. Mixed systems take their elements from `real_atom_types.npy`
in each set. Their `type.raw` supplies only the slot count. For unnamed
systems supply the original order.

Choose an empty destination for each system. For structure files,
`--overwrite` replaces the sets, type files and boundary flag of each
successfully converted system and the batch manifest. This discards labels
stored in those sets. Keep input files and logs outside the output systems
and choose a log path that does not match the input glob.

For molecules, provide a CSV or the first sheet of an XLSX workbook with one SMILES string and one scalar target
per row. The `--property-col` name must match exactly one header after
trimming surrounding spaces and ignoring case. Supply one finite scalar
per row in the desired units. The converter preserves its value. A suffix such as `eV` declares a
unit for the column. Bare numbers use that unit. Conflicting unit suffixes
stop conversion and identify the row. Set
`--train-ratio` strictly between 0 and 1. RDKit generates the
three-dimensional structures with the specified chirality constraints.
Inspect optimization warnings. Unconverged conformers can still enter the
split. Rows with nonfinite coordinates are reported as failures. Replace
these illustrative labels in eV with measured or computed values before
fitting.

```sh
printf 'SMILES,gap\nCCO,1.5\nCN,2.0\n' > molecules.csv
dpa-adapt data convert --input molecules.csv --output molecules \
    --fmt smiles --property-col gap --split-seed 42 --conformer-seed 42
dpa-adapt data validate --data 'molecules/train/*' 'molecules/valid/*'
```

The converter writes `gap.npy` and the original zero-based row indices in
`stru_id.npy`. The root `manifest.json` records each row's destination or
reason for exclusion, the generation seed, hydrogen convention and
optimization result. A single atom at the origin is valid. Distinct atoms
with coincident positions are excluded.

RDKit identifies each molecule by canonical SMILES for both generated
and supplied conformers. For example, `CO` and `OC` stay together.
Supply `--group-col` to group records by study object. Assigning the
same molecule or structure file to conflicting groups raises an error.
`--test-ratio` reserves whole groups before `--train-ratio` splits
the remainder. Leave at least one group in each requested partition.
The `dpa_adapt.json` file in each system preserves the group for each
frame and the declared label units. Keep it with the system.

To use existing coordinates, supply `--mol-dir` and a template
such as `--mol-template 'id{row}.xyz'`. The first row after the header
uses `id0.xyz`. With no usable SMILES, grouping defaults to the
referenced structure file. Identify related files with `--group-col`.
For MOL or XYZ files without RDKit, omit the SMILES column and pass
`--fmt smiles`. SDF and PDB files require RDKit.
Keep the table and every referenced structure outside the output directory.
Use a fresh directory or specify `--overwrite` to replace the entire
directory after staging the manifest and all requested partitions.
