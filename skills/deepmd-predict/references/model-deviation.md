# Find frames where energy models disagree

For scientific selection, train several models independently on the same
data. Use consistent physical conditions, units and energy references.
Compare disagreement with measured errors on validation frames before
choosing a threshold. Models with a shared systematic error can agree.

## Check one trajectory

Run these commands in the water example directory after the two-step
training run. Consecutive checkpoints illustrate the calculation.
Use a fresh output file for each comparison. A matching header permits
appending another block.

```bash
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o spread.out -f 10 --atomic
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o errors.out -f 10 --real_error
```

Use `-s` for a DeePMD NPY system or LMDB trajectory. Supply an element
table when the models use different type orders. Give each member the
required conditions. Distinct defaults for missing temperatures or
electronic states can contribute to disagreement.

The first command measures the root mean square distance of predictions
from their ensemble mean. A single member always has zero spread.
The second command uses the measured value as the center. Each source
needs at least one comparable label. Missing labels, excluded reference
frames and invalid atom slots give `NaN` in affected columns.

| Columns  | Meaning                                                                                                       |
| -------- | ------------------------------------------------------------------------------------------------------------- |
| 1        | `step` is the original frame number times the positive interval `-f`. Each source starts at zero.             |
| 2        | `devi_v` is the deviation of the full virial tensor per real atom in eV/atom.                                 |
| 3–5      | `max_devi_f`, `min_devi_f` and `avg_devi_f` summarize spatial force deviations over valid atoms in eV/Å.      |
| 6        | `devi_e` is the deviation of total energy per real atom in eV/atom.                                           |
| 7 onward | `--atomic` includes spatial force deviations in original slot order. The number of columns can vary by frame. |

For the two fixed-width water frames, check the following results.

```python
import numpy as np

spread = np.loadtxt("spread.out", ndmin=2)
errors = np.loadtxt("errors.out", ndmin=2)
assert spread.shape == (2, 198) and errors.shape == (2, 6)
assert np.isnan(errors[:, 1]).all()  # The water frames have no virial labels.
np.testing.assert_array_equal(spread[:, 0], [0, 10])
np.testing.assert_allclose(spread[:, 2], spread[:, 6:].max(axis=1))
frame = spread[:, 2].argmax()
atom = spread[frame, 6:].argmax()
print("Step", int(spread[frame, 0]), "atom", atom, "eV/Å", spread[frame, 2])
```

## Choose an absolute or relative scale

The default absolute values retain their physical units. Each relative
option requires a finite positive level and produces dimensionless values.

- `--relative 0.1` divides each force deviation by the norm of that
  atom's mean force plus 0.1 eV/Å before the frame statistics.
- `--relative_v 0.5` divides the RMS Frobenius distance of the per-atom
  virial tensors by the Frobenius norm of their mean plus 0.5 eV/atom.
  The resulting `relative_devi_v` uses all nine entries. A common rotation
  preserves the result.

With `--real_error`, the denominator also uses the measured center.
Energy retains its units. The LAMMPS monitor uses the same virial
definition for matching atoms, models and scales. Recalibrate thresholds
based on component ratios or an additional division by three.

## Use open models in Python

From the water example directory, compare the first frame using the
same checkpoints and check the largest force deviation against the file.
The single-precision CPU comparison allows 1e-5 eV/Å for differences
in summation order between one-frame and batched predictions.

```python
import numpy as np
from deepmd import infer
from quickstart.check_predictions import read_frame

frames = read_frame(0)
with (
    infer.open_session("model.ckpt-1.pt") as a,
    infer.open_session("model.ckpt-2.pt") as b,
):
    result = infer.model_deviation([a, b], frames, atomic=True)

assert result.valid("devi_f").all()
spread = np.loadtxt("spread.out", ndmin=2)
np.testing.assert_allclose(result["max_devi_f"][0], spread[0, 2], rtol=0, atol=1e-5)
```

For a multi-task model, pass `task` to `open_session`. Supply measured
values with `reference`. For F frames and S slots give total energy
with shape `(F,)`, total virial with shape `(F, 3, 3)` and forces with
shape `(F, S, 3)`. The comparison divides both energy and virial by
the real atom count. Omit unavailable fields or use `ObservedValues`
to identify missing frames or rows. Check `result.valid(name)` before
using each quantity.

The statistical definitions are adapted from Zeng et al., *J. Chem. Phys.*
159, 054801 (2023), DOI 10.1063/5.0155600, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
