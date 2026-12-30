# DPA4 and DPA4.5 training

DPA4 (SeZM) uses equivariant message passing over the neighbors inside the cutoff. For a new energy model, select a named architecture. Replace the whole `model` section of the [training input](../SKILL.md) with the appropriate preset and dataset type map.

```json
{
  "model": {
    "preset": "dpa4-nano-v20260911",
    "type_map": [
      "O",
      "H"
    ],
    "descriptor": {
      "seed": 42
    },
    "fitting_net": {
      "seed": 42
    }
  }
}
```

The source examples `examples/water/dpa4/input_preset.json` and `examples/water/dpa4/input_dpa45.json` show complete DPA4 and DPA4.5 configurations. The latter uses `dpa4.5-nano-v20261111` and short-range ZBL bridging. Check that the short-range interaction matches the task.

## Model choices

- An explicit `type_map` replaces the preset's map. Keys within the same descriptor or fitting type override individual preset options. Inspect the expanded `out.json`. A copied architecture block can override the grade.
- Use `rcut` in Å for the local environment. Full neighborhoods include every neighbor within the cutoff. Select channels, angular resolution and the number of message-passing blocks through the preset unless a specific architecture is required.
- For `fitting_net.vacuum_ref`, supply consistent isolated-atom energies via `model.preset_out_bias.energy` in type-map order. See `examples/water/dpa4/input_e0.json`. Check that the reference method matches the training labels.
- For charge and spin conditioning, check `descriptor.add_chg_spin_ebd`, the supplied frame values and `descriptor.default_chg_spin`. DPA4.5 presets default to a neutral singlet (`[0, 1]`) for missing frame values. For per-atom magnetic moments use native spin.

Use `training.enable_compile` and `training.enable_tf32` to select execution settings. Verify the actual precision and allow for compilation time on the first step. For an existing checkpoint, preserve its stored architecture and follow the [fine-tuning guide](../../deepmd-finetune-dpa4/SKILL.md).

## Deployment

Choose the [inference settings](../../deepmd-python-inference/references/dpa4-freeze-policy.md) before freezing. Use `dp freeze -c model.ckpt.pt -o model.pt2` and evaluate the archive on the target device. DPA4 and DPA4.5 do not support `dp compress`.
