# DPA-1 for type embeddings and neighbor attention

Use DPA-1 {cite:p}`Zhang_NpjComputMater_2024_v10_p94` to share an embedding network across species and let each neighbor's representation depend on the other neighbors of the same center.
It accepts both standard and mixed-type [datasets](../../data/system.md).

Use this `model.descriptor` in the [water training task](../selection/overview.md#run-a-model-example). The type `dpa1` is an alias of {ref}`se_atten <model[standard]/descriptor[se_atten]>`.
The example uses one attention layer and a 4 Å cutoff.

```json
{
  "type": "dpa1",
  "rcut": 4.0,
  "rcut_smth": 3.5,
  "sel": 48,
  "neuron": [
    8,
    16
  ],
  "axis_neuron": 4,
  "attn": 16,
  "attn_layer": 1,
  "set_davg_zero": true,
  "seed": 1
}
```

The example combines geometric features with the type vector of the central atom before fitting its energy.

| Stage          | Input and result                                                                                |
| -------------- | ----------------------------------------------------------------------------------------------- |
| Pair embedding | Combine one radial input with two 8-component type vectors to produce 16 features per neighbor. |
| Attention      | Mix features across neighbors of the same center using the cosine of each bond angle.           |
| Contraction    | Contract with the environment matrix to obtain $16\times 4=64$ invariant features.              |
| Energy fitting | Append the center's 8 type components and map the 72 inputs to one atomic energy.               |

To [tabulate the radial embedding](#model-compression), set `tebd_input_mode` to `strip` and `attn_layer` to 0 before training.

## Neighbor selection

A standard spin-free DPA-1 energy model uses all eligible neighbors within `rcut`, excluding the pairs specified by `exclude_types`.
The [`sel`](../selection/neighbors.md) value still sets the normalization of the local moments. Keep the trained value when evaluating a checkpoint.

With a full neighborhood, removing a neighbor at `rcut` can cause a jump in energy.
A nonzero radial mean leaves a finite contribution at the cutoff. Smooth attention also includes each neighbor in the softmax denominator until it leaves the cutoff.
For a continuous full-neighborhood cutoff, train with `set_davg_zero` set to `true` and `attn_layer` set to 0.
Specify both explicitly for `se_atten_v2`, which otherwise fits the mean and uses two attention layers.
For molecular dynamics with attention, check energies and forces on both sides of `rcut` with the neighborhood used in the simulation.

[Freezing](../../freeze/freeze.md) preserves the checkpoint's selection by default.
The `--lower-kind nlist` option requests a bounded neighborhood where supported.
It limits the mixed neighbor count to `sel`. A list supplies its sum as a single capacity.
For smooth attention, vacant slots also enter the softmax denominator. Changing the selection can therefore change predictions even when every neighbor fits.
In `concat` mode and in `strip` mode without smoothing, a vacant slot uses the type of the first atom in the frame. A nonzero normalization mean can then make the prediction depend on atom order.
Check energy, force and virial on [identical inputs](../../troubleshooting/model-compatibility.md#reproduce-an-earlier-prediction) after export.

## Type embedding

Let $q_j$ be the normalized radial input from the [SE-A environment matrix](se-e2-a.md#distances-and-the-cutoff) for neighbor $j$ of center $i$.
With [type vectors](type-embeddings.md) $T_j$ and $T_i$, the pair input is $P_j=[T_j,T_i]$, or $P_j=T_j$ for `type_one_side` enabled.

- In `concat` mode, $G_j=\mathcal N([q_j,P_j])$.
- In `strip` mode, $G_j=\mathcal N_r(q_j)\odot[1+w_j\mathcal N_t(P_j)]$. Here $\odot$ denotes elementwise multiplication. The factor $w_j$ is the cutoff weight when `smooth_type_embedding` is true and one otherwise.

{ref}`se_atten_v2 <model[standard]/descriptor[se_atten_v2]>` fixes `tebd_input_mode` to `strip` and `smooth_type_embedding` to true.
Omit both options for this variant.

## Attention and angular resolution

Set `attn_layer` to the number of attention layers. With zero layers, the descriptor uses the pair embeddings directly.
Each layer projects its input $G$ into queries $Q$, keys $K$ and values $V$ of width `attn`.
With `normalize` enabled, each projected vector is normalized before use.
For the default scaling, the logits are $L=QK^{\mathsf T}/\sqrt{d}$, where $d$ is the projected width.

The `dpa1` example uses ordinary attention. Set `smooth_type_embedding` to `true` to apply the cutoff to the attention weights and, in `strip` mode, to the type gate. The `se_atten_v2` variant applies the cutoff in both places.

For ordinary attention, $A$ is the row-wise softmax of $L$ over valid neighbors.
For smooth attention, let $S_{jk}=w(r_{ij})w(r_{ik})$ be the product of the two cutoff weights.
Then $A=S\odot\operatorname{softmax}((L+20)\odot S-20)$.
With `attn_dotr` enabled, the angular gate $R_{jk}$ is the dot product of the two unit directions. Otherwise it is one.
The output projection $W$ maps back to the embedding width,

```math
G'=\operatorname{LayerNorm}\!\left(G+W\!\left((A\odot R)V\right)\right).
```

Keep `attn_mask` false. Attention includes the diagonal.
At `lmax` equal to 1, the final embeddings replace $\mathcal G^i$ in the [SE-A contraction](se-e2-a.md#from-rows-to-atomic-features).
Values 2, 3 and 4 extend the four moment components with real spherical harmonics to 9, 16 and 25 components respectively.
Each added degree has a trainable nonnegative weight.
The invariant width remains `neuron[-1]` times `axis_neuron`, plus `tebd_dim` when `concat_output_tebd` is enabled.

## Model compression

[Compression](../../freeze/compress.md) requires `strip` mode and `resnet_dt` set to false.
It tabulates the type network for any attention depth and the radial network only when `attn_layer` is zero.

With a full neighborhood and zero attention layers, a compressed `.pte` or `.pt2` program looks up the type gates and interpolates the radial table on CPU or GPU.
Both `float32` and `float64` are supported. Forces and virials use derivatives of the interpolation.
With a bounded neighborhood or one or more attention layers, the program evaluates the original networks and the archive stores the tables for conversion.

The attention description adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
