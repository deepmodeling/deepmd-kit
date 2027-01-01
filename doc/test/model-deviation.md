# Measure disagreement between models

An ensemble of independently initialized potentials can help identify structures for labeling {cite:p}`Zhang_PhysRevMater_2019_v3_p23804,Zhang_ComputPhysCommun_2020_v253_p107206`. Train the models on the same data with different seeds. Use the same element order, units, input conditions and energy reference for every model. Agreement alone cannot establish accuracy because all models may share a systematic error.

## Evaluate a trajectory

From the `water` directory of the {ref}`water example <water-example>`, use the two checkpoints to check the command and output layout. The two steps belong to one training run. Use independent models for scientific selection.

```sh
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o spread.out --atomic
```

Use `-m` to list energy models with the same type map. For a multi-task checkpoint, [export each selected task](../freeze/freeze.md) first. Use a fresh output filename for each comparison because the command appends results.

Directory searches with `-s` select NumPy systems and skip HDF5 files. To read [HDF5](../data/data-conv.md#hdf5), pass the file or group explicitly, for example `-s 'converted/water.hdf5#/H2O'`. This command does not accept LMDB or a list file. The short option `-f` sets `--frequency`.

Use the same [input fields](../inference/python.md#supply-model-conditions) for every model. Supply any required frame parameters, atomic parameters, charge and multiplicity, or magnetic moments. When a condition is absent, each model can use its own default. Check that the defaults agree or the deviation may include a change of electronic state or temperature. For spin models, the force columns describe spatial forces only.

The example produces two data rows in `spread.out`. The first eight columns have fixed meanings. With `--atomic`, another 192 columns give force deviations in atom order.

| Column | Name                                     | Interpretation                                                                       |
| ------ | ---------------------------------------- | ------------------------------------------------------------------------------------ |
| 1      | `step`                                   | Frame index starting at zero in each system, multiplied by `--frequency`             |
| 2–4    | `max_devi_v`, `min_devi_v`, `avg_devi_v` | Maximum, minimum and root mean square over the nine virial deviations in eV per atom |
| 5–7    | `max_devi_f`, `min_devi_f`, `avg_devi_f` | Maximum, minimum and arithmetic mean over real atoms' force deviations in eV/Å       |
| 8      | `devi_e`                                 | Deviation of the total energy divided by the real atom count, in eV per atom         |

Set `--frequency` to the positive integer number of simulation steps between stored frames. It changes the step labels only. Padding has type `-1` and contributes neither to the atom count nor to the statistics. Its optional force columns contain zeros except with `--real_error` and missing force labels, when all force columns contain `NaN`. Frames with no real atoms have undefined statistics (`NaN`).

In Python, reuse the arrays from [predicting one frame](../inference/python.md#predict-one-periodic-frame). The result has the same columns.

```python
from deepmd.evaluation.model_devi import calc_model_devi
from deepmd.infer import DeepPot

with DeepPot("model.ckpt-1.pt") as first, DeepPot("model.ckpt-2.pt") as second:
    spread = calc_model_devi(coord, cell, atype, [first, second], atomic=True)

print(spread.shape, spread[0, 4])
```

This prints `(1, 200)` and the largest force deviation in the first frame.

## Interpret the statistics

For a frame with $N$ real atoms, consider each model's energy per atom $E/N$, force vector $\mathbf F_i$ on atom $i$, and virial per atom $\Xi/N$. Write $\langle\cdot\rangle$ for the arithmetic mean over all models. The component deviations and the vector force deviation are

```math
\begin{aligned}
d_E &= \sqrt{\left\langle (E/N-\langle E/N\rangle)^2\right\rangle},\\
d_{F,i} &= \sqrt{\left\langle \|\mathbf F_i-\langle\mathbf F_i\rangle\|_2^2\right\rangle},\\
d_{V,\alpha\beta} &= \sqrt{\left\langle
(\Xi_{\alpha\beta}/N-\langle\Xi_{\alpha\beta}/N\rangle)^2
\right\rangle}.
\end{aligned}
```

The average over models uses the ensemble size as the denominator. The force norm sums three squared Cartesian components. The virial summary `avg_devi_v` is $\sqrt{\sum_{\alpha,\beta} d_{V,\alpha\beta}^2/9}$.

## Relative model deviation

For a trajectory spanning a wide range of forces, choose finite positive reference levels in the same units as the absolute quantities {cite:p}`Zeng_EnergyFuels_2021_v35_p762`. The normalized deviations are dimensionless.

- `--relative` supplies the force level $l_F$ in eV/Å. Divide each $d_{F,i}$ by $\|\langle\mathbf F_i\rangle\|_2 + l_F$, including the optional atom columns.
- `--relative_v` supplies the virial level $l_V$ in eV per atom. Divide all nine $d_{V,\alpha\beta}$ in one frame by the same denominator $\|\langle\Xi/N\rangle\|_\mathrm{F} + l_V$. The Frobenius norm uses all nine components.

Both options apply before taking the maximum, minimum and average. Energy deviations retain their units.

Set thresholds separately for the [LAMMPS monitor](../third-party/lammps-command.md#monitor-model-deviation). Its `relative_v` uses the absolute mean of each component separately. LAMMPS also applies its output unit factors to relative deviations.

## Compare with labels

With `--real_error`, the command uses each available reference label in place of the ensemble mean. This gives the root mean square error of the individual predictions about the reference. Relative errors also use the label in the denominator.

```sh
dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt -s datasets/water/tiny -o errors.out --real_error
```

The water data have force and energy labels, so the virial columns are `NaN`. Each system needs at least one energy, force or virial label. Use [`dp test`](test.md) for a single model's error report.

The definitions are adapted from Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
