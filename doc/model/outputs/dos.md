# Fit the electronic density of states

Use DeepDOS {cite:p}`Zeng_PhysRevB_2022_v105_p174109` to predict a spectrum
on a fixed energy grid. The fitting network gives one spectrum $g_i$ per
atom. The system spectrum at bin $k$ is $g_k=\sum_i g_{ik}$.

## Prepare spectra

Choose a common energy origin, spacing and bin order before preparing the
[systems](../../data/system.md). For example, subtract each frame's Fermi energy
and interpolate the spectra onto the same grid. Keep the grid for plotting.
The model predicts the values at its bins and does not infer their energies.

Set `model.fitting_net.type` and `loss.type` to `dos`. Set `numb_dos` in the
fitting network to the number of bins $B$. Use consistent units, conventionally
states per eV. For $N$ atoms, each frame in a `set.*` directory has these
possible labels.

| Label file     | Values per frame                                              | Direct loss | Cumulative loss |
| -------------- | ------------------------------------------------------------- | ----------- | --------------- |
| `dos.npy`      | $B$ total values                                              | `dos`       | `cdf`           |
| `atom_dos.npy` | $N \times B$ values in coordinate order, bins varying fastest | `ados`      | `acdf`          |

Use the suffixes above with `start_pref_*` and `limit_pref_*`. Set both
weights to zero to omit a term. Keep at least one term active and supply
its labels. By default `dp train` enables only `ados`.

For total DOS labels alone, set `start_pref_dos` and `limit_pref_dos`
to 1 and `start_pref_ados` and `limit_pref_ados` to 0. Before fitting both
terms, compare the sum of the atomic labels with the total at each bin.
The silicon example uses both terms with equal weights. Its reference
spectra differ in this check, so the model cannot fit both exactly.

The direct terms compare the spectra bin by bin. The cumulative terms
compare the running sums $C_k=\sum_{q=0}^k g_q$ along each spectrum.
For a uniform spacing $\Delta E$, a rectangular approximation to the
integrated DOS is $\Delta E\,C_k$. The loss uses $C_k$ itself, so changing
the grid spacing also changes the relative scale of the two objectives.

Each term averages squared errors over the observed components. Atomic terms
use real sites with valid model outputs. In `dos.out` the global RMSE uses residuals divided
by each frame's atom count, while the global objective uses total spectra.

## Check a silicon spectrum

Run from a fresh copy of the source `examples/` directory. This DPA4C Nano
example checks one training frame. The spectral units and energy grid
are unspecified, so compare by bin index only. Use a separate system
to measure generalization.

```{include} ../../../examples/properties/dos/README.md
---
start-after: <!-- dos -->
end-before: <!-- /dos -->
---
```

`dp test` requires `dos.npy`. Adding `-a` also requires `atom_dos.npy`.
The first frame has 32 atoms and 250 bins. Expect 250 data rows in
`dos/check.dos.out.0` and 8,000 in `dos/check.ados.out.0`. Each row pairs the
reference value with its prediction. For frame DOS errors per atom,
`dp test` divides by the frame's total number of real atoms.
