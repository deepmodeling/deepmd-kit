# DPA3 training

DPA3 propagates node, edge and angle features. Choose the depth and widths together with the two cutoff neighborhoods. In a source checkout, `examples/water/dpa3/input_torch.json` and `examples/water/dpa3/input_torch_dynamic.json` give complete examples.

## Model input

Replace the entire `model` section of the [training input](../SKILL.md) for an oxygen and hydrogen dataset. The selections are examples. Check counts for each cutoff on the target systems.

```json
{
  "model": {
    "type_map": [
      "O",
      "H"
    ],
    "descriptor": {
      "type": "dpa3",
      "repflow": {
        "n_dim": 128,
        "e_dim": 64,
        "a_dim": 32,
        "nlayers": 6,
        "e_rcut": 6.0,
        "e_rcut_smth": 5.3,
        "e_sel": 120,
        "a_rcut": 4.0,
        "a_rcut_smth": 3.5,
        "a_sel": 30,
        "smooth_edge_update": true,
        "use_exp_switch": true
      },
      "precision": "float32",
      "seed": 1
    },
    "fitting_net": {
      "neuron": [
        240,
        240,
        240
      ],
      "precision": "float32",
      "seed": 2
    }
  }
}
```

The node, edge and angle dimensions control the feature widths. Increasing `nlayers` increases message-passing depth. The angle cutoff and selection apply to a subset of the edge neighborhood. Check the peak memory with representative dense frames when selecting batch sizes.

## Dynamic selection

When neighbor counts vary, consider `use_dynamic_sel` under `repflow`. Keep `smooth_edge_update` enabled. Choose `e_sel` and `a_sel` large enough to cover the desired neighbors. A positive `sel_reduce_factor` rescales the normalization. For example, with selections of 1200 and 300 and a factor of 10, the normalization uses 120 and 30. The selection limits remain 1200 and 300.

For adaptation from existing weights, read the [DPA3 fine-tuning guide](../../deepmd-finetune-dpa3/SKILL.md) before changing the representation.
