# SE-T for explicit three-body embeddings

Use {ref}`se_e3 <model[standard]/descriptor[se_e3]>` to apply a nonlinear embedding to the angle-dependent interaction of two neighbors around a center {cite:p}`Wang_NuclFusion_2022_v62_p126013`.
The number of neighbor pairs grows quadratically with the neighbor count.
For a long radial range, consider a shorter SE-T cutoff alongside [SE-R](se-e2-r.md) in a [hybrid](hybrid.md).

Use this `model.descriptor` in the [water training task](../selection/overview.md#run-a-model-example). It uses a 3.5 Å cutoff and automatic [neighbor capacities](../selection/neighbors.md).

```json
{
  "type": "se_e3",
  "rcut": 3.5,
  "rcut_smth": 3.0,
  "sel": "auto",
  "neuron": [
    2,
    4,
    8
  ],
  "seed": 1
}
```

After training starts, check that `hybrid.out.json` reports `sel` as `[12, 20]`.
The final width of `neuron` gives the number of features per center, eight in the example.

## Angular features

Let $\mathbf u_{ij}$ be the three directional entries of the normalized [SE-A environment row](se-e2-a.md#distances-and-the-cutoff).
The scalar $z_{ijk}=\mathbf u_{ij}\cdot\mathbf u_{ik}$ contains both the cosine of the angle at $i$ and radial factors.
Only the directional entries enter this dot product.

Write $J_a$ for the slots of neighbor type $a$, $N_a$ for their configured count and $\mathcal N_{ab}$ for the network associated with a pair of types.
The descriptor sums the averages of the nonempty type blocks,

```math
\mathcal D^i =
\sum_{\substack{a\leq b\\N_a N_b>0}}
\frac{1}{N_a N_b}
\sum_{j\in J_a}\sum_{k\in J_b}
z_{ijk}\,\mathcal N_{ab}(z_{ijk}).
```

Different types contribute one block per unordered type pair.
Within a same-type block, both orders of each pair and the diagonal $j=k$ contribute.
The output is rotationally invariant and has no rotation basis.

## Type embedding

For a shared network across species and one mixed neighbor capacity, use [SE-T with type embeddings](se-e3-tebd.md).

## Model compression

To tabulate the scalar embedding of $z_{ijk}$, use `dp freeze --compress` on the checkpoint or `dp compress` on a frozen `.pte` or `.pt2` file.
A portable `.dp` model can use existing angular tables but cannot build them. Check [which programs use the tables](../../freeze/compress.md#choose-a-compatible-model) before timing inference.

The derivation adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
