# Train DPA3 with bond and angle features

Choose DPA3 {cite:p}`Zhang_npjComputMater_2026_DPA3` to control which bonds contribute angular information as well as which atoms exchange messages. Use `model.descriptor.type` equal to `dpa3` with [standard or mixed-type data](../../data/system.md).

## Train a water model

Work in a fresh copy of the source tree's `examples/` directory. Copy the {download}`water training input <../../../examples/training/hybrid/input.json>` to `dpa3.json` there. Replace the entire `model.descriptor` object with this definition.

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

Set `training.save_ckpt` to `dpa3/model.ckpt` and `training.disp_file` to `dpa3.out` to keep the results separate. Run both commands from `examples/`.

```bash
dp train dpa3.json
dp test -m dpa3/model.ckpt-2.pt -s datasets/water/validation -n 1
```

Check the resolved settings in `out.json` and the energy and force errors on one validation frame. Two training steps check the workflow. Assess accuracy on independent structures spanning the densities and compositions of interest.

## Set bond and angle neighborhoods

DPA3 uses two graphs in a line graph series. Atoms form the first graph, with a directed edge for each selected neighbor. The edges become vertices in the second graph. Two bonds from the same central atom define an angle. For a center $i$ and neighbors $j,k$, the angle feature uses a regularized form of the geometric cosine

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

Keep `a_rcut` at most `e_rcut` and `a_sel` at most `e_sel`. The angle count grows quadratically with the number of eligible bonds per center. Check [neighbor counts](../selection/neighbors.md) for both cutoffs before increasing `a_sel`. With the polynomial switch, smoothing starts at the corresponding `*_rcut_smth` value. With `use_exp_switch` enabled, that value sets the exponential decay scale. Choose it so the weight is negligible at the cutoff.

To enable dynamic selection, set both `use_dynamic_sel` and `smooth_edge_update` to true. Dynamic selection still respects both upper bounds. It uses `e_sel / sel_reduce_factor` and `a_sel / sel_reduce_factor` as the neighbor counts for normalization. For the input above, raising the bounds from 48 and 24 to 480 and 240 and setting the reduction factor to 10 preserves the normalization scales.

## Choose how features interact

A RepFlow layer updates bonds from their endpoint atoms and, with `update_angle` enabled, from the angles they form with nearby bonds. Atomic features combine messages from neighboring atoms and bonds. By default these updates all use the incoming features. With `sequential_update`, the layer updates bonds first, then angles, then bonds from angles, then atoms. Set `update_angle` to true and `update_style` to `res_residual` for sequential updates.

The final invariant feature vector for each atom has width `n_dim`. Turning on `concat_output_tebd` appends the type embedding, also of width `n_dim`. To distinguish identical geometries in different electronic states, enable `add_chg_spin_ebd` and supply the [frame charge and spin multiplicity](../outputs/spin.md#frame-charge-and-spin-multiplicity). Supply `default_chg_spin` only when a missing state has a known interpretation.

The `a_compress_rate` setting reduces feature widths inside angular messages. For deployment, [freeze](../../freeze/freeze.md) DPA3 without `--compress`. It does not support tabulated inference.
