# Interpret model deviation

Follow the [ensemble workflow](/skills/deepmd-predict/references/model-deviation.md)
to calculate deviations or compare predictions with labels.

Use an ensemble to identify structures for labeling
{cite:p}`Zhang_PhysRevMater_2019_v3_p23804,Zhang_ComputPhysCommun_2020_v253_p107206`.

## Interpret the statistics

For a frame with $N$ real atoms, compare each model's total energy per
atom $E/N$, force vector $\mathbf F_i$ on atom $i$ or full virial per
atom $\Xi/N$. Denote the chosen quantity from model $m$ by $X_m$.
For $M$ models, the default center $c$ and absolute deviation $d$ are

```math
c = \frac{1}{M}\sum_{m=1}^M X_m,\qquad
d = \sqrt{\frac{1}{M}\sum_{m=1}^M \|X_m-c\|^2}.
```

Use the absolute value for energy, the Euclidean norm for each force
and the Frobenius norm for the virial. The squared Frobenius norm
sums the squares of all nine tensor entries, including both entries
of each off-diagonal pair.

## Relative model deviation

For a trajectory spanning a wide range of forces and virials, choose
reference levels suited to the application {cite:p}`Zeng_EnergyFuels_2021_v35_p762`.

For example, consider two models with per-atom virials of 3 and 1 eV/atom
in the $xx$ entry and zero elsewhere. Their absolute deviation is 1 eV/atom.
For a level of 0.5 eV/atom the relative deviation is $1/(2+0.5)=0.4$.
Rotating the frame by 45 degrees about the $z$ axis changes the individual
components and leaves the ratio at 0.4. See the
[LAMMPS monitor](../third-party/lammps-command.md#monitor-model-deviation)
for unit conversion and atom selection.

## Compare with labels

With `--real_error`, each available reference label replaces $c$.
For the preceding example a measured value of 1 eV/atom in the $xx$
entry gives a relative RMS error of $\sqrt{2}/1.5$. Use
[`dp test`](/skills/deepmd-predict/references/held-out-evaluation.md) to evaluate one model's accuracy.
