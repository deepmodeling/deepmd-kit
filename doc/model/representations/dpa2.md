# Train DPA-2 with local attention

Choose DPA-2 {cite:p}`Zhang_npjComputMater_2024_v10_p293` to initialize each atom from a larger neighborhood and then exchange information over shorter bonds. In the water example, a neighbor 3.6 Å from an oxygen contributes to its initial environment within 4 Å. The two subsequent layers exchange messages along bonds within 3 Å.

## Train a water model

Work in a fresh copy of the source tree's `examples/` directory. Copy the {download}`water training input <../../../examples/training/hybrid/input.json>` to `dpa2.json` there. Replace the entire `model.descriptor` object with this definition.

```json
{
  "type": "dpa2",
  "repinit": {
    "rcut": 4.0,
    "rcut_smth": 3.5,
    "nsel": 48,
    "neuron": [
      8,
      16
    ],
    "axis_neuron": 4,
    "use_three_body": true,
    "three_body_rcut": 3.0,
    "three_body_rcut_smth": 2.5,
    "three_body_sel": 24
  },
  "repformer": {
    "rcut": 3.0,
    "rcut_smth": 2.5,
    "nsel": 24,
    "nlayers": 2,
    "g1_dim": 32,
    "update_g1_has_attn": false,
    "update_g2_has_attn": true,
    "update_h2": false
  },
  "seed": 1
}
```

Set `training.save_ckpt` to `dpa2/model.ckpt` and `training.disp_file` to `dpa2.out` to keep the results separate. Run both commands from `examples/`.

```bash
dp train dpa2.json
dp test -m dpa2/model.ckpt-2.pt -s datasets/water/validation -n 1
```

Check the resolved settings in `out.json` and the energy and force errors on one validation frame. Two training steps check the workflow. Assess accuracy on independent structures spanning the densities and compositions of interest.

For your own [energy model](../outputs/energy.md), set `model.descriptor.type` to `dpa2`. Use [standard or mixed-type data](../../data/system.md) and specify the element order in `model.type_map`. The descriptor needs two blocks.

- {ref}`repinit <model[standard]/descriptor[dpa2]/repinit>` combines interatomic distances, directions and element embeddings. Set `tebd_dim` for the embedding width. Enable `use_three_body` to add an explicit three-body contribution to the initial atomic features.
- {ref}`repformer <model[standard]/descriptor[dpa2]/repformer>` uses invariant atomic features, invariant pair features and directional pair vectors over `nlayers` layers. The water input enables pair attention with `update_g2_has_attn` and keeps the directional vectors fixed with `update_h2` set to false. The energy fitting network reads the final atomic features. With `concat_output_tebd` enabled it also receives the atom's element embedding.

Share the descriptor across [training tasks](../../train/multi-task-training.md) when learning common atomic environments from datasets with separate energy fits.

## Neighbor selection

Set `rcut` and `rcut_smth` in Å in both blocks. Smoothing starts at `rcut_smth` and ends at `rcut`. Set `nsel` to a total neighbor count across elements or use `"auto"` for an estimate from the training data. Both `repinit.rcut` and `repinit.nsel` must exceed their `repformer` counterparts after automatic selection. Check the resolved values in `out.json`, especially for sparse data where the two estimates can coincide.

The neighborhood depends on the model.

- An ordinary spin-free energy model uses every eligible neighbor within each cutoff when `repinit.use_three_body` is false, `repinit.tebd_input_mode` is `concat` or `strip` and both blocks set `set_davg_zero` to true. Keep `nsel` fixed when reproducing a model. It still enters the normalization of Repformer messages.
- The three-body water example uses bounded neighborhoods. Each block keeps at most `nsel` neighbors in distance order. The three-body term has its own `three_body_rcut`, `three_body_rcut_smth` and `three_body_sel`. Choose capacities that do not decrease as the corresponding cutoffs increase. Check [neighbor counts](../selection/neighbors.md) on dense configurations to detect truncation.

[Freezing](../../freeze/freeze.md) preserves the trained neighborhood by default. Requesting `--lower-kind nlist` bounds neighbor counts even for a full-neighborhood model. Truncation can change energies, forces and virials. Check atomic virials separately if you use them, because their allocation can change even when the same neighbors are retained.

## Model compression

To prepare the example for compression, set `repinit.tebd_input_mode` to `strip` before training. This separates type and radial embeddings so the type contribution can be precomputed and the radial function tabulated. Keep `repinit.resnet_dt` false. The [compressed archive](../../freeze/compress.md) stores the tables, but the exported DPA-2 program evaluates the original network.
