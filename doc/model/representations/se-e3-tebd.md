# SE-T with type embeddings

Choose {ref}`se_e3_tebd <model[standard]/descriptor[se_e3_tebd]>` to share a three-body embedding across types.
Use this `model.descriptor` in the [water training task](../selection/overview.md#run-a-model-example) for a 3.5 Å cutoff and 32 [mixed neighbor slots](../selection/neighbors.md).

```json
{
  "type": "se_e3_tebd",
  "rcut": 3.5,
  "rcut_smth": 3.0,
  "sel": 32,
  "neuron": [
    2,
    4,
    8
  ],
  "tebd_dim": 8,
  "seed": 1
}
```

A list for `sel` contributes its sum as one capacity. There are no fixed slots per species.

## Type embedding

Let $T_j$ and $T_k$ be the [type vectors](type-embeddings.md) of the neighbors, and $z_{ijk}$ the directional dot product from [SE-T](se-e3.md#angular-features).
For mixed capacity $N_c$, the descriptor includes every ordered pair of slots, including $j=k$,

```math
\mathcal D^i = \frac{1}{N_c^2}\sum_{j,k=1}^{N_c}z_{ijk}G_{ijk}.
```

With `tebd_input_mode` set to `"concat"`, a single network computes $G_{ijk}=\mathcal N([z_{ijk},T_j,T_k])$.
With `"strip"`, an angular network and a type-pair network contribute separately,

```math
G_{ijk}=\mathcal N_s(z_{ijk})\odot
\left[1+w(r_{ij})w(r_{ik})\mathcal N_t([T_j,T_k])\right].
```

Here $\odot$ denotes elementwise multiplication.
The two [cutoff weights](se-e2-a.md#distances-and-the-cutoff) multiply the type term when `smooth` is enabled. Otherwise that factor is one.
With `concat_output_tebd` enabled, the fitting network receives the final angular width plus `tebd_dim`, or $8+8=16$ features per center in the example.

## Model compression

[Compression](../../freeze/compress.md) requires `"strip"` so the angular network has only one scalar input.
Set `tebd_input_mode` before training and [build the angular tables](se-e3.md#model-compression) from the trained checkpoint or frozen model.
