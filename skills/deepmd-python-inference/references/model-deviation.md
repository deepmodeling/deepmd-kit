# Find frames where energy models disagree

For scientific selection, train several models with different initial
seeds on the same data. Use identical ordered type maps, units, energy
references and input conditions in every model. Compare the spread with
measured errors on independent validation frames before choosing a
threshold for labeling. Shared systematic errors can give small spread.

## Check one trajectory

In `water/`, use `datasets/water/tiny` and the DPA4C Nano checkpoints
`model.ckpt-1.pt` and `model.ckpt-2.pt` from the first training run in
`dp skills read deepmd-train`. These consecutive checkpoints
cannot represent an independently trained ensemble. Use fresh paths
because `dp model-devi` appends to the output files.

```bash
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o spread.out -f 10 --atomic
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o errors.out -f 10 --real_error
```

Directory searches select NumPy systems. For HDF5, pass the file or
group explicitly with `-s`. This command accepts neither LMDB nor a
list file. Use `-f` for the step interval.

Supply the `fparam`, `aparam`, `charge_spin` or `spin` data the models
require for prediction. Each model can use its own default for an
omitted condition. Check that all members use the same electronic
state and temperature. To select a specific multi-task head, open
each checkpoint with `head` in Python or freeze the selected tasks
first with `dp skills read deepmd-freeze`.
The command accepts no task selector.

The first command measures dispersion about the ensemble mean. For each
component, subtract the mean, square the residuals, average over all
models and take the square root. For each atom's force, sum the three
squared Cartesian residuals before averaging and taking the square root.

| Columns, starting at 1 | Interpretation                                                                                                 |
| ---------------------- | -------------------------------------------------------------------------------------------------------------- |
| 1                      | `step` starts at zero per system. `-f` takes a positive integer. `-f 10` labels successive frames 0, 10, 20, … |
| 2–4                    | Maximum, minimum and root mean square of the nine virial component deviations in eV/atom                       |
| 5–7                    | Maximum, minimum and arithmetic mean of the force deviations over real atoms in eV/Å                           |
| 8                      | Deviation of total energy divided by the real atom count in eV/atom                                            |
| 9 onward               | With `--atomic`, each atom's force deviation in input order. Ignore zeros at padded slots.                     |

The second command uses each reference label as the center. It reports
the RMS error of the individual models about that label. Each system
needs at least one measured energy, force or virial. Missing labels
yield `NaN` in the affected columns. Missing force labels also give `NaN`
at padded slots with `--atomic`. The water data have no virial labels.

```python
import numpy as np

spread = np.loadtxt("spread.out", ndmin=2)
errors = np.loadtxt("errors.out", ndmin=2)
assert spread.shape == (2, 200) and errors.shape == (2, 8)
assert np.isnan(errors[:, 1:4]).all()
np.testing.assert_array_equal(spread[:, 0], errors[:, 0])
np.testing.assert_allclose(spread[:, 4], spread[:, 8:].max(axis=1), equal_nan=False)
frame = spread[:, 4].argmax()
atom = spread[frame, 8:].argmax()
print("Step", int(spread[frame, 0]))
print("Atom with largest force deviation", atom)
print("Force deviation of that atom (eV/Å)", spread[frame, 4])
print("Maximum RMS force error over all atoms in this frame (eV/Å)", errors[frame, 4])
```

Expect step 10, atom 59 (zero-based), a maximum force deviation near
0.102 eV/Å and a maximum force error near 3.88 eV/Å. The two maxima
can occur on different atoms. To inspect a specific atom's error,
also request `--atomic` with `--real_error`. For component errors of
one model, read
`dp skills read deepmd-python-inference references/held-out-evaluation.md`.

## Choose an absolute or relative scale

The default absolute values retain their physical units. Relative
deviations use finite positive reference levels and are dimensionless.

- `--relative 0.1` divides each force deviation by the norm of that
  atom's mean force plus 0.1 eV/Å.
- `--relative_v 0.05` divides all nine virial deviations by a shared
  denominator, the Frobenius norm of the frame's mean virial per atom
  plus 0.05 eV/atom.

These example levels illustrate units. Select levels for the application.
Normalization precedes the frame statistics. With `--real_error` the
denominator uses the measured label. Energy retains its units. Calibrate
thresholds separately for LAMMPS because its relative virial convention
uses individual components.

## Use open models in Python

Continue in the Python session from “Predict the first water frame” in
`dp skills read deepmd-python-inference`.
The Python result has the same columns. This comparison accounts for the
precision of the text file.

```python
from deepmd.evaluation.model_devi import calc_model_devi

with DeepPot("model.ckpt-1.pt") as a, DeepPot("model.ckpt-2.pt") as b:
    assert a.get_type_map() == b.get_type_map() == order
    values = calc_model_devi(coords, cells, types, [a, b], frequency=10, atomic=True)
np.testing.assert_allclose(values, np.loadtxt("spread.out"), rtol=1e-6, equal_nan=False)
```

For conditioned models pass the corresponding arrays as keywords. To
compare against labels, pass `real_data` with the available keys `energy`,
`virial` and `force`. For `B` frames with `N` atom slots, supply energy and
virial **per real atom** with shapes `(B, 1)` and `(B, 9)` and unscaled
forces with shape `(B, N, 3)`. In this mapping an omitted key gives `NaN`
and a value of `None` selects the ensemble mean. The command line reads
ordinary total energy and virial labels and normalizes them for you.

The statistical definitions follow Zeng et al., *J. Chem. Phys.*
159, 054801 (2023), DOI 10.1063/5.0155600, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
