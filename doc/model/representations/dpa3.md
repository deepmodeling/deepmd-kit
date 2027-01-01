# Train DPA-3 with bond and angle features

Choose DPA-3 {cite:p}`Zhang_npjComputMater_2026_DPA3` to control which bonds contribute angular information as well as which atoms exchange messages. Use `model.descriptor.type` equal to `dpa3` with [standard or mixed-type data](../../data/system.md).

## Train a water model

Use the following `model.descriptor` in the [water training task](../selection/overview.md#run-a-model-example).

```json
{
  "type": "dpa3",
  "repflow": {
    "n_dim": 32,
    "e_dim": 16,
    "a_dim": 8,
    "nlayers": 2,
    "e_rcut": 4.0,
    "e_rcut_smth": 3.5,
    "e_sel": 48,
    "a_rcut": 3.0,
    "a_rcut_smth": 2.5,
    "a_sel": 24,
    "smooth_edge_update": true
  },
  "seed": 1
}
```

Check `model.descriptor.repflow` in `hybrid.out.json`. The example allows up to 48 neighbors for bonds and 24 for angles at each center.

## Set bond and angle neighborhoods

Each selected neighbor defines a directed bond with the central atom. Two eligible bonds at the same center form an angle. In the first graph, bonds connect atoms. In the second, angles connect bonds. For a center $i$ and neighbors $j,k$, the angle feature uses a regularized form of the geometric cosine

```math
\cos\theta_{jik} =
\frac{\mathbf r_{ij}\cdot\mathbf r_{ik}}
     {|\mathbf r_{ij}|\,|\mathbf r_{ik}|},
\qquad
\mathbf r_{ij} = \mathbf r_j - \mathbf r_i .
```

Use {ref}`repflow <model[standard]/descriptor[dpa3]/repflow>` to select both neighborhoods. Distances are in Å. Each selection counts neighbors across all types, in order of increasing distance.

| Settings                         | Meaning                                                                    |
| -------------------------------- | -------------------------------------------------------------------------- |
| `e_rcut`, `e_rcut_smth`, `e_sel` | Bond cutoff, smoothing scale and maximum neighbors per atom.               |
| `a_rcut`, `a_rcut_smth`, `a_sel` | Cutoff, smoothing scale and maximum neighbors per atom for forming angles. |
| `n_dim`, `e_dim`, `a_dim`        | Widths of atom, bond and angle features.                                   |
| `nlayers`                        | Number of message-passing layers.                                          |

Keep `a_rcut` at most `e_rcut` and `a_sel` at most `e_sel`. With angle features enabled, $m$ eligible bonds at one center give $m^2$ ordered pairs, including $j=k$. The angle embedding takes the regularized cosine divided by $\sqrt{\pi}$. Check [neighbor counts](../selection/neighbors.md) for both cutoffs before increasing `a_sel`.

For dynamics, set `smooth_edge_update` to true as in the example. With the default false setting, the bond update can jump at the angle cutoff. The polynomial switch starts smoothing at `*_rcut_smth` and reaches zero at the cutoff. With `use_exp_switch` enabled, `*_rcut_smth` sets a decay scale. Choose it so the remaining weight at the cutoff is negligible.

To enable dynamic selection, set both `use_dynamic_sel` and `smooth_edge_update` to true. Dynamic selection still respects both upper bounds. It uses `e_sel / sel_reduce_factor` and `a_sel / sel_reduce_factor` as the neighbor counts for normalization. For the input above, raising the bounds from 48 and 24 to 480 and 240 and setting the reduction factor to 10 preserves the normalization scales.

## Choose how features interact

A RepFlow layer updates bonds from their endpoint atoms and, with `update_angle` enabled, from the angles they form with nearby bonds. Atomic features combine messages from neighboring atoms and bonds. By default these updates all use the incoming features. With `sequential_update`, the layer updates bonds first, then angles, then bonds from angles, then atoms. Set `update_angle` to true and `update_style` to `res_residual` for sequential updates.

The final invariant feature vector for each atom has width `n_dim`. Turning on `concat_output_tebd` appends the type embedding, also of width `n_dim`. To distinguish identical geometries in different electronic states, enable `add_chg_spin_ebd` and supply the [frame charge and spin multiplicity](../outputs/spin.md#frame-charge-and-spin-multiplicity). Supply `default_chg_spin` only when a missing state has a known interpretation.

Set `model.descriptor.trainable` to `false` to freeze the type and electronic state embeddings and the RepFlow projections. With `update_style` set to `res_residual`, the residual scales remain trainable. They start at zero in a freshly initialized descriptor with frozen projections.

The `a_compress_rate` setting reduces feature widths inside angular messages. For deployment, [freeze](../../freeze/freeze.md) DPA-3 without `--compress`. It does not support tabulated inference.
