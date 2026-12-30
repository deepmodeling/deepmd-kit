# Transfer DPA4, DPA4.5 and DPA4C potentials

## Match the source architecture and physical inputs

Inspect the trusted checkpoint with `dp show source.pt --json`. For
a multi-task source use `dp show source.pt model-branch --json` and
choose a task by the reference method and labels it represents.
Compare the selected definition with the target's resolved input after
a short fit.

| Family                 | Check before transferring                                                                                                                                                                                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DPA4 (SeZM) and DPA4.5 | Look for the `dpa4` descriptor. Match angular degrees and orders, per-block schedules, channels, radial basis, parity, environmental initialization, fitting type and widths. The DPA4.5 presets enable reflection symmetry and frame charge and multiplicity conditioning. |
| DPA4C                  | Look for `dpa4c`. Check the block count, degree channels, radial modes, cutoffs, density normalization and fitting. Nano uses an `ener` fitting. Start with the original uncompressed checkpoint when changing the element order.                                           |

DPA4 and DPA4C require pretrained weights for each requested element.
Use a permutation or subset of the source symbols with a compatible
fitting. For new elements, obtain a model covering them or train a new
one. Keep all ordered tables and exclusions aligned with the target
symbols. A grade such as Nano alone does not establish compatibility.

- When `descriptor.add_chg_spin_ebd` is enabled, put one row of total
  charge and spin multiplicity in `set.*/charge_spin.npy` per frame,
  in that order. Keep `nopbc` next to `type.raw` for isolated systems.
  The DPA4.5 presets default missing states to `[0, 1]`. A non-null
  target `default_chg_spin` overrides the source. A missing or null
  value can inherit the source default during fine-tuning. Check
  `out.json` and verify a known charged or nonsinglet frame against
  explicit inputs as in `dp skills read deepmd-data references/molecules.md`.
- To keep isolated-atom references, supply `model.preset_out_bias.energy`
  in the target and verify `fitting_net.vacuum_ref`. Match the energy
  convention of the new labels. An explicit element reference state
  takes precedence over the descriptor default. Check isolated atoms
  at the prescribed states. See
  `dp skills read deepmd-model references/reference-energies.md`.
- Preserve `bridging_method`, `bridging_truncation`, `bridging_clamp` and
  `bridging_support` when keeping the short-range repulsion. Adding a
  bridge changes the energy to be learned. Refit and check energy and
  force curves across the transition. Verify long-range settings and
  all required charges, cells and frame or atomic parameters.
- For a fixed descriptor set `model.descriptor.trainable` to `false`
  while keeping the fitting trainable. Check the feature comparison in
  `dp skills read deepmd-finetune references/transfer.md`. Training
  with LoRA adapters is unsupported.

## Fine-tune one task

The DPA4C procedure is in `dp skills read deepmd-finetune`. For DPA4.5,
start in an empty directory and use the matching packaged input. Keep
the parent's checkpoint and the target output in separate directories.

```bash
dp skills example water
cd water
export DEVICE=cpu
dp train quickstart/dpa4.5.json -o source.out.json
dp show dpa4.5/model.ckpt-2.pt descriptor fitting-net type-map --json
mkdir downstream
cp -R quickstart datasets downstream/
cd downstream
dp train quickstart/dpa4.5.json --finetune ../dpa4.5/model.ckpt-2.pt --use-pretrain-script
dp test -m dpa4.5/model.ckpt-2.pt -s datasets/water/tiny -n 0
```

Verify the inherited architecture in `out.json`, both steps in
`dpa4.5.out` and two frames in the test output. This checks transfer
only. For your own input, retain the original `model.type` and
task-level settings and select `--task NAME` for a multi-task source.
The shared-task procedure in
`dp skills read deepmd-finetune references/dpa3.md` also applies to
ordinary DPA4 fittings. Share the full descriptor and preserve the
model settings in every branch.

## Adapt and merge a mixture of experts

An expert model combines shared weights with contributions selected by
a router. To try this on DPA4.5, return to the parent `water/` directory.
This example adds expert weights to the ordinary source. Their additional
contributions start at zero.

```bash
cd ..
python - <<'PY'
import json
from pathlib import Path

cfg = json.loads(Path("quickstart/dpa4.5.json").read_text())
cfg["model"]["descriptor"]["moe"] = {}
cfg["model"]["fitting_net"]["moe"] = {}
cfg["training"].update(save_ckpt="experts/model.ckpt", disp_file="experts.out")
with open("experts.json", "x") as stream:
    json.dump(cfg, stream, indent=2)
PY
dp train experts.json --finetune dpa4.5/model.ckpt-2.pt --use-pretrain-script -o experts.out.json
dp moe-merge experts/model.ckpt-2.pt --elements O H --charge-spin 0 1 -o merged.pt
dp test -m merged.pt -s datasets/water/tiny -n 0
```

Check `experts.out.json` for both `moe` sections. When inheriting an
existing expert network, its settings take precedence. Match the
expert count and the ordered `moe.element` list. A new task starts
without the source task's individual increments. An expert fitting
retains the shared network even with `RANDOM`. Keep `dim_case_embd`
at zero for that fitting.

Merge an active router before deployment.

- Use a `.pt` checkpoint. Add `--task NAME` only for multi-task input,
  where it is required. The result represents one task.
- `--charge-spin 0 1` selects a neutral singlet for a conditioned router.
  Omitting the option uses the model default. Merge separately for
  each required electronic state. The selected state becomes the
  inference default. Isolated-atom references keep their own states.
- `--elements O H` retains individual contributions for O and H.
  `--elements all` retains every available element contribution.
  Omitting this option uses shared weights only. The type map stays
  intact. Keep element contributions if `moe.mat_prob` was zero.
- For an equivalence check retain all relevant element weights.
  Evaluate the original selected task and `merged.pt` with identical
  geometries and the selected state. Compare energy, force and virial
  component by component, as in the restart comparison in
  `dp skills read deepmd-finetune references/transfer.md`. Dropping
  element contributions can change predictions and needs its own
  validation. A merged checkpoint supports inference and further
  transfer. Keep the original full checkpoint for restart.

## Initialize a native-spin target

Use a spin-free source of the same descriptor family with the identical
ordered `type_map` and a single learned component. Set `model.spin.use_spin`
for the magnetic elements. Choose `native:soc` or `native:nonsoc` for
`model.spin.scheme` according to the reference calculations. DPA4 needs
`descriptor.use_env_seed` enabled. Use `loss.type` equal to `ener_spin`
and follow `dp skills read deepmd-interactions references/spin.md` for
the moments and magnetic force labels. Frame multiplicity alone cannot
supply atomic moments. Native spin cannot be combined with
`model.long_range`.

- Widening the first fitting layer's input must preserve its residual
  structure. For a residual-capable layer, the output width must differ
  from the input width and twice that width both before and after
  widening. If incompatible, configure a fresh fitting and deliberately
  select `RANDOM`, checking which descriptor it selects.
- For DPA4C with a `dpa4_ener` fitting, automatic hidden widths inherit
  the source widths. Explicit widths and the layer count must match.
  Magnetic inputs are calibrated from target data before the energy
  bias correction. Shared descriptors use shared calibration.
- Preserve the active magnetic elements on transfer from a native-spin
  source and on restart. Check the magnetic-site mask, energy, atomic
  forces and magnetic forces on independent configurations. Reverse all
  moments at fixed geometry in zero field and check that energy is
  unchanged and magnetic forces reverse.

## Export the validated potential

Select the numbered target checkpoint using validation results. For the
single-task DPA4.5 example, run from `water/downstream/`.

```bash
dp freeze -c dpa4.5/model.ckpt-2.pt -o tuned.pt2
dp test -m tuned.pt2 -s datasets/water/tiny -n 0
```

Use full neighborhoods. DPA4 and DPA4.5 do not support `--compress`.
For DPA4C check tabulation restrictions, target hardware, precision
and same-frame agreement with `dp skills read deepmd-freeze`.
