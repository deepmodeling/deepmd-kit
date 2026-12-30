# DeNS direct forces and denoising

`reference.json` records CPU float64 results from `SeZMModel` and `DeNSLoss`
at `ff78ea25652927d55a888ba6c433073aba02a125` (PyTorch 2.13.0, NumPy 2.3.5).
The six atoms come from `model_compression/data/set.000` in the PyTorch tests
at that revision. One O–H bond crosses the periodic boundary. The Cartesian
coordinates and cell are in Å, energies in eV and forces in eV/Å.

## Fixed model and sample

Construct the DPA4 model from `model` and activate the `dens` head with `loss`
before assigning parameters. The reference used `get_model`,
`prepare_model_for_loss` and `get_loss`. Keep the model in training mode,
both label availability flags at one and both learning rates at one. Use
the same weights for each pass without taking an optimizer step.

`weights` contains all trainable arrays of the descriptor and active head,
keyed relative to the atomic model. To load the descriptor, use the recorded
type map and two types, strip the `descriptor.` prefix and replace the
corresponding `@variables` in its serialized record. Keep the derived
constants from construction. The three normally zero projections
`blocks.0.so2_conv.post_focus_mix.weight`,
`blocks.0.ffns.0.so3_linear_2.weight` and `output_ffn.so3_linear_2.weight`
use successive draws of `rng.normal(0, 0.3, shape)` with one generator
`rng = np.random.default_rng(7)` to exercise direct forces on clean inputs.

Apply the fixed per-type energy offsets and common energy scale in
`statistics`. The direct-force scale `dens_force_rmsd` is the square root
of the mean squared vector norm of the six force labels.

## Reproduce the comparisons

- `expected.clean` uses `dens_prob=0` and the original coordinates without
  force conditioning.
- `expected.mixed` uses the recorded loss. Add `dens_std * noise_target`
  to `input.coord` before building neighbors. Pass the physical force labels
  as `force_input` and apply `corruption.noise_mask` to their embedding.
  The first four atoms receive noise and the last two remain clean.
  The reference sampled the mask and normalized noise with
  `torch.manual_seed(5)` immediately before the loss call. Replay the stored
  arrays directly to avoid dependence on a random number generator.
- `expected.mixed_mse` reuses the mixed predictions and changes only
  `loss_func` to `mse`.

## Independent graph and readout checks

Both inputs have 20 directed edges within 4 Å. The minimum-image neighbor
counts in atom order are 4, 2, 4, 4, 4, 2. At degree zero, the force embedding
uses `norm(F) / sqrt(12π)`. At degree one, it uses `(-Fy, Fz, -Fx) / sqrt(4π)`.
Apply the corresponding degree's projection, mask the result and add it to
the initial node features. For each vector head, project the final degree-one
features along the channel axis. Decode the resulting coefficients
`(a, b, c)` as `sqrt(4π / 3) * (-c, -a, b)`. The energy head splits the hidden
linear output into equal halves `v` and `g`, then projects `v * SiLU(g)`.

Compare `atom_energy`, `energy` and `force` in physical units.
`force` is the direct head on all atoms. The normalized mixed output
selects `denoising_force_norm` at corrupted sites and
`force / dens_force_rmsd` elsewhere. Only clean sites enter the reported
force MAE or RMSE.

For MAE, sum the absolute normalized frame energy error weighted by 20,
the clean normalized force error norms weighted by 20 and the corrupted
noise error norms weighted by 10. Divide the sum by six. MSE uses the
squared normalized energy error and the mean squared Cartesian error per
vector with the same weights and denominator. Compare `grad` against the
derivatives of the total MAE objective with respect to the indicated
parameter arrays in their stored layout. The clean objective has zero
derivative with respect to the force embedding and the denoising head.
