# Linear energy model

Set `model.type` to `"linear_ener"` to combine atomic energy contributions. The {ref}`weights <model[linear_ener]/weights>` follow the order of `models`. Use one number per component, `"mean"` for the arithmetic mean or `"sum"` for the sum.

Each component must support mixed atom types. For example, the following model averages two learned contributions for water with different cutoff radii.

```json
{
  "model": {
    "type": "linear_ener",
    "type_map": [
      "O",
      "H"
    ],
    "models": [
      {
        "descriptor": {
          "type": "se_atten",
          "sel": 120,
          "rcut": 6.0,
          "attn_layer": 0
        },
        "fitting_net": {
          "type": "ener"
        }
      },
      {
        "descriptor": {
          "type": "se_atten",
          "sel": 48,
          "rcut": 4.0,
          "attn_layer": 0
        },
        "fitting_net": {
          "type": "ener"
        }
      }
    ],
    "weights": [
      0.5,
      0.5
    ]
  }
}
```

See the [complete training input](../../examples/water/linear/input.json) for a sum of two learned models. A component can also supply a [tabulated pair potential](pairtab.md#combination-with-a-pairwise-potential).
