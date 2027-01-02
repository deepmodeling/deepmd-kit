# Set the objective, sampling, schedule and precision

Start with one short fit on representative data. Record its resolved
input, training curve and validation errors. Change one setting at a
time and compare on the same held-out frames. Use
`dp skills read deepmd-train references/own-data.md` for a complete input.

## Match the loss to the labels

For `loss.type` equal to `ener` the model predicts a total energy.
Forces are its negative coordinate derivatives. The virial measures
its response to cell strain at fixed fractional positions. Fitting
all three constrains one energy surface. Check signs, units, atom
order and electronic state before adjusting the objective.

| Label           | File, with N atoms per frame                   | Loss suffix |
| --------------- | ---------------------------------------------- | ----------- |
| Frame energy    | `energy.npy`, one total in eV                  | `e`         |
| Forces          | `force.npy`, 3N components in eV/Å             | `f`         |
| Frame virial    | `virial.npy`, nine components in eV, row-major | `v`         |
| Atomic energies | `atom_ener.npy`, N values in eV                | `ae`        |

Set both `start_pref_*` and `limit_pref_*` to the same positive value
for constant supervision or to zero to disable a term. At least one
term must be active. The water template uses constant unit weights
for `e` and `f`. The schema defaults for an `ener` loss without these
overrides are 0.02 to 1 for `e`, 1000 to 1 for `f` and zero for `v`
and `ae`. For different endpoints the current weight is
`limit + (start - limit) × lr / start_lr`. During warmup it therefore
depends on the instantaneous rate as well.

To fit measured virials, set `loss.start_pref_v` and `loss.limit_pref_v`
to a positive weight and check for `rmse_v_trn`. Convert stress to
virial using the source sign and volume convention. With tensile-positive
stress, virial is minus cell volume times stress in compatible units.
For symmetric references, `loss.symm_virial` compares the symmetric
parts of both tensors. Look for `rmse_symm_v` and use
`dp test --symm-virial` for the same convention.

### Compare errors of differently sized systems

For a frame with N included atoms, default mean squared error (MSE)
uses the squared total energy residual divided by N. The virial term
uses the mean of the nine squared residuals divided by N. At equal
energy error per atom, twice as many atoms give twice the energy
penalty. Set `loss.intensive_ener_virial` to `true` to divide by N²
and give these frames equal energy penalties. Keep total labels in the
files. The force term averages squared errors over the included Cartesian
components. Each target uses only its labeled data.

For ordinary MSE, interpret `lcurve.out` as follows.

- `rmse_e_trn` and `rmse_v_trn` use per-atom residuals in eV regardless
  of the size weighting. `rmse_f_trn` uses force components in eV/Å.
- `rmse_trn` is the square root of the weighted objective. Its scale
  changes with weights and normalization. Compare individual errors
  against physical tolerances when selecting a run.
- `_val` columns use sampled validation data. `training.disp_avg`
  averages each training metric over successful updates with observations
  for that quantity. A missing label or an empty selection contributes
  nothing. A measured zero counts.
  Full-set ranking uses the separate validation log.

### Change the penalty for a specific reason

- For less sensitivity to large residuals, choose `loss_func: "mae"`
  for mean absolute errors, or `loss_func: "huber"`
  for a quadratic penalty with linear tails. Set `huber_delta` to one
  threshold or three in energy, force, virial order. Energy and virial
  thresholds apply per atom. Huber diagnostics still report RMSE.
  `f_use_norm: true` applies MAE or Huber to the force error vector length.
- For forces spanning many scales, a positive `relative_f` in eV/Å
  divides each atom's residual by its reference force norm plus that
  shift. The resulting force diagnostic is dimensionless. Use `dp test`
  to check absolute errors as well.
- For selected atoms, enable the `pf` weights and supply one nonnegative
  weight per atom in `atom_pref.npy`. This adds to ordinary `f` unless
  both `f` weights are zero. The weighted MSE denominator counts included
  components. `use_default_pf: true` supplies unit weights when absent.
  Huber excludes relative or weighted forces, generalized force and
  full Hessian losses.
- For spin forces or second derivatives, read
  `dp skills read deepmd-model`. For additional outputs, read
  `dp skills read deepmd-properties`.

## Choose a batch and sampling distribution

Set `training.training_data.batch_size` per rank. An integer requests a
frame count and a list gives one count per expanded system. Start with
1 for large frames. For systems with different numbers of atoms, choose
a budget in atom slots. A padding slot (`-1`) counts toward the
budget even though it contributes no labels.

| Setting        | Effect                                                                                                         |
| -------------- | -------------------------------------------------------------------------------------------------------------- |
| `"auto:512"`   | Round the frame count up to reach at least 512 slots in a full batch. Plain `"auto"` uses 32.                  |
| `"max:512"`    | Round down to stay within 512, allowing one larger frame alone.                                                |
| `"filter:512"` | Apply the upper bound and exclude larger systems or individual oversized LMDB frames. Check the retained data. |
| `"mix:512"`    | Pack LMDB frames by stored width, including padding. For rectangular batches, count each at the largest width. |

A single frame larger than the `mix` budget forms its own batch.
Check `n_bch` and `prob` in the startup summary. The default `auto_prob`
of `"prob_sys_size"` uses batch counts for NPY systems and
retained frame counts for systems within a single LMDB database.
`"prob_uniform"` balances expected sampled frame counts per system,
accounting for unequal batch sizes. Equal batch probabilities can yield
unequal numbers of frames.

For NPY, give one `sys_probs` entry per retained system in
expansion order. With `filter:512`, omit systems with more than 512
atom slots in `type.raw`. The nominal batch count uses all sets in a
system together. Six stored frames at batch size two give three batches,
even with three frames in each of two sets. Normally each batch draws
one system. With `mixed:4` each frame draws a system separately. All
eligible systems must then have matching boundary conditions. Omit
`sys_probs` in groups containing LMDB.
For multiple sources in such a group, use `prob_sys_size` or
`prob_uniform`. To assign a source a fixed share of updates, give it
its own group with `prob`. Set
`training.training_data` to a list like this with your paths.

```json
[
  {
    "systems": [
      "data/bulk"
    ],
    "batch_size": "max:512",
    "prob": 0.7
  },
  {
    "systems": [
      "data/surfaces"
    ],
    "batch_size": "max:256",
    "prob": 0.3
  }
]
```

Check group probabilities separately from probabilities within each
group. Groups without `prob` divide the unassigned share in proportion
to batch counts. When all groups have weights, they must sum to one.
See `dp skills read deepmd-data references/lmdb.md` for packing and
storage details.

For repeated fits, set `training.stat_file` to a new HDF5 path ending
in `.h5` or `.hdf5`, or a directory for NumPy statistics.
`stat_file_mode: "update"` fills missing entries. Switch to `"read"`
for concurrent use once complete. Rebuild in a fresh location after
changing data or model settings. A checkpoint restores its own statistics
without needing the original cache.

`model.data_stat_nbatch` limits the number of nonempty batches used for
initial statistics. NPY uses a single pass per system in storage order,
applying `numb_copy` and retaining a short final batch. In LMDB, frames
of the same stored width and indexed label set share a budget across
internal systems. Sampling for statistics leaves the training cursor
unchanged.

## Choose steps and learning rates

Set `training.numb_steps` for a fixed batch budget or `training.numb_epoch`
for nominal passes, including fractions. Random sampling can repeat
frames. `training.seed` controls sampling. Keep descriptor and fitting
seeds fixed as well for comparisons.

Set a positive `learning_rate.start_lr`. Choose either `stop_lr` or
`stop_lr_ratio`, a fraction of `start_lr`. Set `learning_rate.type`
according to the desired schedule.

| Type     | Main choice                                                                                                                                               |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exp`    | Set `decay_steps` for stepped exponential decay. `smooth: true` changes the rate each step. An explicit `decay_rate` fixes the interval multiplier.       |
| `cosine` | Use a smooth decay over the post-warmup steps with small slopes at both ends.                                                                             |
| `wsd`    | Hold the peak rate until the last `decay_phase_ratio` fraction. Choose `inverse_linear`, `linear` or `cosine` for `decay_type` and use a positive target. |

For optional warmup, set either `warmup_steps` or `warmup_ratio` and
leave at least one decay step. Warmup starts at
`warmup_start_factor × start_lr`, zero by default.

The first successful update uses schedule index 0. The two-step water
example skips warmup and multiplies the learning rate by √0.1 after
each update. The curve reports `lr` values of `1.0e-03` and `3.2e-04`.
The configured target of `1.0e-04` is at index 2, after the last update.

The default `optimizer.type` is `Adam`. `AdamW` decouples weight decay
from the adaptive gradient. `HybridMuon` applies Muon to eligible
matrices and uses Adam or AdamW for other parameter groups. Choose
the optimizer before starting a run. A positive
`training.gradient_max_norm` clips the gradient norm. Zero disables
clipping. Check the source of large gradients before clipping them.

## Set and verify precision

Check `model.descriptor.precision` and `model.fitting_net.precision`
in the resolved input. The water template uses float32 for both.
Automatic mixed precision (AMP) is off by default. To keep it off, omit
`training.enable_amp` or set it to `null`. For a baseline, also keep
`training.enable_tf32` false.

- To enable AMP on a supported GPU, set `training.enable_amp` to
  `"bf16"` or `"fp16"`. DPA4 and DPA4.5 use it for interaction blocks
  and spin-free DPA4C for edge features. Native-spin DPA4C uses full
  precision. On NVIDIA GPUs the minimum compute capabilities are 8.0
  for BF16 and 7.0 for FP16. On CPU an
  explicit request warns and runs without AMP. FP16 uses dynamic loss
  scaling. A rejected update consumes a batch but leaves the rate
  schedule at the same index.
- `"bf16:0.9"` uses BF16 for the first 90% of the total steps, rounded
  down, then disables AMP and TF32. Restart uses the absolute step.
  Hessian supervision disables AMP and TF32 for the derivative calculation.
- Set `validating.amp_infer` and `validating.tf32_infer` independently.
  Both default to false. Training validation ignores `DP_AMP_INFER` and
  `DP_TF32_INFER`. Hold validation precision fixed when comparing runs.

## Diagnose a run

| Observation                                | First check                                                                                                                                                     |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Missing column or `nan` in a single term   | Confirm both loss weights, the selected task, the label file and the availability of valid labels in that batch. An unsampled task can have no training result. |
| Nonfinite total on a labeled batch         | Identify the first failing batch. Check finite inputs, units, short contacts, periodic cells and the learning rate. Repeat with AMP and TF32 disabled.          |
| Training improves while validation worsens | Compare repeated full validations. Inspect mismatched references or states, and error by composition. Keep the best validated checkpoint.                       |
| Unexpectedly small errors                  | Check for overlap between splits, repeated geometries, missing labels or a relative error reported as an absolute one.                                          |
| Memory exhaustion                          | Reduce the per-rank batch, then inspect atom counts and the densest neighborhoods. A single large frame can exceed memory even at batch size 1.                 |

For a longer run, enable `training.tensorboard`, set `tensorboard_log_dir`
to `"log"` and choose `disp_freq`. With the optional TensorBoard
package installed, run `tensorboard --logdir log` in the run directory.
Inspect `train/learning_rate` and `Default/train/rmse_f` for a single
ordinary force task. Set `training.profiling` to `true` to record
steps 17–19 of this invocation, or up to its last three steps for a
shorter run. The default file is `timeline.json`, or
`timeline.rank<R>.json` for rank R in a distributed run.

With a suitable compiler, set `training.enable_compile` to `true` to
compile supported parts of the model during training. To compile sampled
and full validation as well, set `validating.compiled_infer` to `true`.
Validation requires both switches for compilation. Standalone `.pt`
prediction runs eagerly.

Choose the device with `DEVICE`. On NVIDIA GPUs with the required operators
installed, `DP_CUDA_TRAIN=1` enables individual CUDA kernels.
For built-in models, level `2` uses the same operators as level `1`.
Confirm actual execution in a trace and
compare errors, startup, steady step time and memory at the same
batch size and precision before adopting a change.
