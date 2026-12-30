# DPA4C training

DPA4C uses compact equivariant features and a full cutoff neighborhood. Start with a preset such as the one in `examples/water/dpa4c/input.json`. Replace the whole `model` section of the [training input](../SKILL.md) for the target system.

```json
{
  "model": {
    "preset": "dpa4c-nano-v20260911",
    "type_map": [
      "O",
      "H"
    ],
    "descriptor": {
      "use_amp": false,
      "seed": 42
    },
    "fitting_net": {
      "seed": 42
    }
  }
}
```

An explicit `type_map` replaces the preset's map. Within a component, explicit keys take precedence. Check the expanded architecture in `out.json`. Keep `training.enable_compile` and `training.enable_tf32` under `training`.

## Model choices

- `channels` controls width, `lmax` sets the angular resolution and `radial_modes` controls type-pair radial flexibility. `n_blocks` controls the message-passing depth. For multiple blocks use one cutoff or a non-increasing list of cutoffs.
- The model includes all neighbors within the cutoff. Do not specify a neighbor capacity with `sel`. Check dense frames and short contacts when assessing memory and stability.
- If isolated atoms should have known energies, set `fitting_net.vacuum_ref` with matching isolated-atom energies in `model.preset_out_bias.energy`. Preserve the element order, energy units and reference method.
- If the descriptor uses charge and spin conditioning, verify the required frame inputs and defaults before training and when validating the exported model.

## Freeze and optionally compress

Select the inference precision for the target device before export. Use a plain archive as the accuracy reference. For a model and device that support compression, build a separate compressed archive directly from the same checkpoint.

```bash
export DP_TF32_INFER=0
export DP_AMP_INFER=0
dp freeze -c model.ckpt.pt -o model.pt2
dp freeze -c model.ckpt.pt -o compressed.pt2 --compress
dp test -m model.pt2 -s test_system -n 30 -d plain
dp test -m compressed.pt2 -s test_system -n 30 -d compressed
```

Compare energies, forces and virials on the same frames, including the structures expected during dynamics. Keep the training checkpoint for further training. Use the tested archive and a compatible runtime for deployment.
