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
dp train quickstart/dpa4.5.json -o dpa4.5.out.json &&
dp show dpa4.5/model.ckpt-2.pt descriptor fitting-net type-map --json &&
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

DPA4.5 enables charge and multiplicity conditioning by default. Missing
states default to the neutral singlet `[0, 1]` during training and
prediction. For a fresh fit, set `default_chg_spin` to `null` to
require an explicit state for every frame. Set `model` as below with
your element order.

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

Prepare the systems and check the expanded options with
`dp skills read deepmd-data references/molecules.md`. Compare an ion
or a nonsinglet with the neutral singlet at the same geometry. For
fine-tuning, check inheritance of the source default with
`dp skills read deepmd-finetune references/dpa4.md`.

Charge and multiplicity condition the descriptor for every atom in the frame.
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
python - <<'PY' &&
import json
from pathlib import Path
from deepmd.config.presets import expand_model_preset

config = json.loads(Path("quickstart/dpa4.5.json").read_text())
config["model"] = expand_model_preset(config["model"])
config["training"].update(disp_file="manual.out", save_ckpt="manual/model.ckpt")
with open("manual.json", "x") as stream:
    json.dump(config, stream, indent=2)
PY
dp train manual.json -o manual.out.json
```

Before customizing, compare `model.type_map`, `model.descriptor` and
`model.fitting_net` in `manual.out.json` and `dpa4.5.out.json`. For a
hand-designed model set both `model.type` and
`model.descriptor.type` to `dpa4`, `model.fitting_net.type` to
`dpa4_ener`, and set the desired options explicitly. Starting from just
these type names uses bare component defaults rather than `v20261111`
preset settings, leaving `parity`, `add_chg_spin_ebd`, `readout_norm`
and `vacuum_ref` off, `basis_type` at `bessel` and `density_floor` unset.

When changing depth or width, update the coupled settings together.

- `l_schedule` sets the degree of each block and the number of blocks,
  taking precedence over `n_blocks` and `lmax`. Without it, `n_blocks`
  repeats `lmax`. On a DPA4.5 preset, override `l_schedule` or set it to
  `null` to change depth or degree. Keep each `m_schedule` order
  between zero and its block's degree. For increasing degrees, set
  `full_attn_res` and `block_attn_res` to `none`.
- For `rcut`, `mixing_layers` and `ffn_blocks`, use a single value or one
  per block. The largest cutoff sets the search radius. Compare memory
  and step time at the intended density before adding neighbors or layers.
- `focus_dim` sets each message stream's width. Zero uses `channels`.
  A positive `n_atten_head` must divide that width or, with
  `atten_f_mix`, the combined width across `n_focus` streams.
- Native spin requires `use_env_seed`. For all fields and defaults,
  run `dp doc-train-input`.

With `use_element_prior` enabled, DPA4 assigns La–Lu and Ac–Lr to group 3,
standardizes each feature over all 118 elements and selects rows in
`type_map` order. Reloading a checkpoint preserves the recorded prior.

The presets use `float32` descriptor and fitting weights. Mixed precision
is off by default. For training options and checks, see
`dp skills read deepmd-train references/optimization.md`.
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
