# Select and customize DPA4.5 or DPA4 (SeZM)

Use DPA4.5 when directional information should propagate across several
neighbor shells. Features transform with rotations. A scalar energy fit
is rotation invariant and its forces rotate with the structure. DPA4.5
also sets `parity` to true for invariance of energy under inversion.
These presets use the `dpa4` model and descriptor with the `dpa4_ener`
fitting network. `dpa4.5` is part of a preset name.

## Run Nano

In a new directory run `dp skills example water` and `cd water`. Keep
`quickstart/dpa4.5.json` as supplied for this check. The model treats
these water frames as neutral singlets.

```bash
export DEVICE=cpu
dp train quickstart/dpa4.5.json -o dpa4.5.out.json
dp show dpa4.5/model.ckpt-2.pt descriptor fitting-net type-map --json
dp test -m dpa4.5/model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Expect steps 1 and 2 in `dpa4.5.out`, O and H in that order, and finite
errors on the first frame. Check `model.descriptor.l_schedule` in
`dpa4.5.out.json`. For Nano, `[1, 2]` means two interaction blocks even
when the expanded input also shows the defaults `n_blocks: 3` and
`lmax: 3`.

Omit `sel`. DPA4 uses the full cutoff neighborhood, even if an input
contains a small count, `"auto"` or `"auto:factor"`. None of these
values requests a preliminary survey. Training data still determine
the density normalization and fitted bias.

## Select the electronic state

For a fresh fit to nonperiodic molecules with known states on every
frame, use the following `model` value with your element order. Setting
`default_chg_spin` to `null` requires an explicit state and exposes missing
files. Use the full procedure in `dp skills read deepmd-data references/molecules.md`
to replace the water data, train and check the actual states used.

```json
{
  "preset": "dpa4.5-nano-v20261111",
  "type_map": [
    "O",
    "H"
  ],
  "descriptor": {
    "add_chg_spin_ebd": true,
    "default_chg_spin": null
  }
}
```

Put `nopbc` next to `type.raw` for a nonperiodic system. Each
`set.*/charge_spin.npy` must follow the coordinate order with one
`[Q, M]` row per frame. `Q` is the total charge in elementary charges
and `M = 2S + 1` is the spin multiplicity for total spin `S`. Use
integral values. The embedding tables accept `-100 <= Q <= 99` and
`0 <= M <= 99`. Physical multiplicities start at 1. A neutral singlet is
`[0, 1]`, a singly charged positive doublet `[1, 2]`.

All DPA4.5 presets enable `add_chg_spin_ebd`. Omitting the override above
leaves `default_chg_spin` at `[0, 1]` for missing states during training
and prediction. Inspect the expanded options and compare `dp test`
predictions on a known nonsinglet or ion to `DeepPot.eval` with the
explicit `charge_spin` argument. Compare that same geometry at `[0, 1]`
as a control. If the model predicts the same values at both states, the
comparison cannot establish which state was read.

The two columns condition the descriptor for every atom in the frame.
Use `fparam` for independent fitting inputs, such as temperature. Atomic
magnetic moments need `model.spin` and vector data. See
`dp skills read deepmd-interactions references/spin.md`.
For isolated-atom references under explicit electronic states, see
`dp skills read deepmd-model references/reference-energies.md`.

## Choose a grade

Use `dpa4.5-<grade>-v20261111` as `model.preset`. Widths below are
`channels` for atom features and effective `focus_dim` for each message
stream. Each list runs from the first to the last block.

| Grade | Atom / message width | `n_focus` | `l_schedule`           | `mixing_layers`        |
| ----- | -------------------- | --------- | ---------------------- | ---------------------- |
| nano  | 32 / 32              | 1         | 1, 2                   | 2, 3                   |
| mini  | 48 / 32              | 1         | 1, 2, 2                | 2, 2, 3                |
| neo   | 48 / 32              | 2         | 2, 2, 3                | 2, 2, 3                |
| air   | 128 / 64             | 1         | 2, 2, 3, 3             | 2, 3, 3, 4             |
| plus  | 128 / 64             | 1         | 3, 3, 4, 4, 4          | 3, 3, 4, 4, 4          |
| pro   | 128 / 64             | 2         | 4, 4, 4, 5, 5, 5       | 3, 3, 3, 4, 4, 4       |
| max   | 256 / 128            | 2         | 5, 5, 5, 5, 6, 6, 6, 6 | 3, 3, 3, 3, 4, 4, 4, 4 |

Try Mini for an extra exchange at modest width, or compare Mini with
Neo for greater angular resolution and two message streams. Higher
degrees increase the number of angular components. A larger cutoff
increases the number of neighbors per atom. Check the densest frames
and compare validation errors at the same training budget before
increasing either.

For DPA4, the `dpa4-<grade>-v20260911` catalog includes the seven names
above plus `ultra`. `v20260820` covers Nano through Pro. These are
distinct architectures with constant degree per model and no frame
conditioning by default. The model aliases `DPA4`, `SeZM` and `sezm`
select `dpa4`. Check the exact version before transferring weights.

## Write an explicit input

Generate the complete preset fields and your overrides from the installed
catalog. This keeps the precise architecture when changing one field.
The result has no `preset` key. Omitted input fields take their usual
component defaults.

```bash
python - <<'PY'
import json
from pathlib import Path
from deepmd.config.presets import MODEL_PRESETS, expand_model_preset

print(*sorted(MODEL_PRESETS), sep="\n")
config = json.loads(Path("quickstart/dpa4.5.json").read_text())
config["model"] = expand_model_preset(config["model"])
config["training"].update(disp_file="manual.out", save_ckpt="manual/model.ckpt")
with open("manual.json", "x") as stream:
    json.dump(config, stream, indent=2)
PY
dp train manual.json -o manual.out.json
```

Before customizing, compare `model` in `manual.out.json` and
`dpa4.5.out.json`. For a hand-designed model set both `model.type` and
`model.descriptor.type` to `dpa4`, `model.fitting_net.type` to
`dpa4_ener`, and set the desired options explicitly. Starting from just
these type names leaves `parity` and `add_chg_spin_ebd` off.

| Setting                                | Effect and constraints                                                                                                                                                                                                                                                              |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rcut`, `sel`                          | Use one positive cutoff in Å or one per block. The graph covers the largest cutoff. All eligible neighbors contribute at each radius. Selection metadata does not affect the neighborhood or normalization.                                                                         |
| `basis_type`, `n_radial`, `env_exp`    | The presets use 16 fixed Gaussian centers (`gaussian/fix`). `gaussian` and `bessel` train the centers or frequencies. Append `/fix` to keep them fixed. An integer `env_exp` of 5 applies a smooth envelope to messages only. A pair gives radial and message exponents separately. |
| `density_floor`                        | DPA4.5 sets 8.0, a multiplier of the training mean of the cutoff-weighted neighborhood mass at each radius. It limits amplification in sparse environments. Use a positive multiplier or `null` for a fixed floor.                                                                  |
| `l_schedule`, `m_schedule`             | The degree list determines both depth and degree. Without it, `n_blocks` repeats `lmax`. Each order around the bond must be between zero and the block degree. Without an order list, `mmax` caps the order in every block at 1 by default.                                         |
| `mixing_layers`, `ffn_blocks`          | Set the message mixing depth and the number of feed-forward updates per block. Use an integer or one entry per block. Update all per-block lists together. Rising degrees require `full_attn_res` and `block_attn_res` set to `none`.                                               |
| `focus_dim`, `n_focus`, `n_atten_head` | Zero width uses `channels`. Each focus stream gets its own width. Positive head counts divide that width, or the combined width when `atten_f_mix` is true. Zero heads uses a weighted sum.                                                                                         |
| `radial_so2_mode`, `radial_so2_rank`   | Nano uses `none` for elementwise radial scaling. `degree` mixes angular degrees with coefficients shared across channels. `degree_channel` makes the coefficients channel dependent. Here positive rank limits the factorization and zero uses the full kernel.                     |
| `kmax`, `so3_readout`                  | DPA4.5 uses frame order zero for its angular grids. Nano through Plus use `mlp` to combine angular features before extracting scalars. Pro and Max use `none` to read only the final scalar channels.                                                                               |
| `use_env_seed`, `readout_norm`         | DPA4.5 uses neighborhood information at initialization and normalizes the readout. Native spin requires `use_env_seed` enabled.                                                                                                                                                     |
| `fitting_net.neuron`                   | `[0]` selects one gated hidden layer whose width is derived from the fitting input. The width rounds eight thirds of the input dimension up to a multiple of 32. A list of positive widths gives explicit layers.                                                                   |

The descriptor and fitting weights are `float32`. The water input disables
`descriptor.use_amp`, which otherwise defaults to true for DPA4.
`training.enable_amp` can override this training policy. Check precision
with `dp skills read deepmd-train references/optimization.md`.
Freeze DPA4 and DPA4.5 with the
default full neighborhood and omit `--compress`. For radial tabulation,
see `dp skills read deepmd-model references/dpa4c.md`.

## Share weights across tasks

In a multi-task input, a preset beside `model_dict` supplies defaults
for each task and the referenced descriptor and fitting entries in
`shared_dict`. A task can select its own preset. Confirm the expanded
architecture and reference table in each task. For a complete shared
model input, see `dp skills read deepmd-train references/multitask.md`.

For a mixture of experts, add `"moe": {}` to the DPA4 descriptor, the
energy fitting, or both. The default router mixes eight experts with
a hidden width of 64 and one activation layer. It uses task and element,
and in a conditioned descriptor also the electronic state. `element`
defaults to true. A list of symbols limits element-specific weights.
Keep `dim_case_embd` at zero for a fitting with experts. A positive
`n_experts` requires element-specific weights in a fitting or an
unconditioned descriptor.

`mat_prob` is the probability of training a frame with only the shared
element weights, 0.37 by default. If it is zero, retain element-specific
weights when merging. Before freezing, select the task and electronic
state for `dp moe-merge` as described in
`dp skills read deepmd-finetune references/dpa4.md`.
