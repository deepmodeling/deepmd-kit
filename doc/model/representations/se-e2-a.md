# SE-A for radial and angular features

Use {ref}`se_e2_a <model[standard]/descriptor[se_e2_a]>` when bond angles matter and each neighbor can be embedded from its distance and type.
Two neighbors at fixed distances can change the descriptor by changing their angle.
Use the rotation basis from SE-A for [tensor fitting](../outputs/tensor.md).

To [train SE-A alone](../selection/overview.md#run-a-model-example), replace `model.descriptor` in a copy of the [hybrid input](hybrid.md) with the first object from its `list`. This component uses a 4 Å cutoff.
Check [`sel`](../selection/neighbors.md) again whenever you increase the cutoff.

## Distances and the cutoff

Let $\mathbf r_{ij}=\mathbf r_j-\mathbf r_i$, $r_{ij}=\lVert\mathbf r_{ij}\rVert$ and $\hat{\mathbf r}_{ij}=\mathbf r_{ij}/r_{ij}$.
For periodic systems, use the position of the neighboring image.
Choose the smoothing radius $r_s$ (`rcut_smth`) and cutoff $r_c$ (`rcut`) in Å with $0\leq r_s<r_c$.
For positive distances and zero `env_protection`, the radial input is $s(r)=w(r)/r$, where

```math
w(r)=
\begin{cases}
1 & r<r_s,\\
1-10x^3+15x^4-6x^5 & r_s\leq r<r_c,\\
0 & r\geq r_c,
\end{cases}
\qquad x=\frac{r-r_s}{r_c-r_s}.
```

The switch and its first two derivatives join continuously at both boundaries.
A physical neighbor supplies the row $s(r_{ij})(1,\hat{\mathbf r}_{ij})$ of the environment matrix.
Vacant slots start with zero rows. The descriptor applies the stored shifts and scales to these rows.
Setting `set_davg_zero` to `true` removes the shift.

## From rows to atomic features

Write $\mathcal R^i$ for the normalized matrix with shape $(N_c,4)$, where $N_c$ is the sum of the per-type capacities.
An embedding network transforms each radial entry into one row of $\mathcal G^i$ with $M$ values.
Set `type_one_side` to `true` to choose the network by neighbor type alone. Otherwise both center and neighbor types select it.

Let $M$ be the last width in `neuron` and $A$ be `axis_neuron`, with $1\le A\le M$.
The first $A$ columns of $\mathcal G^i$ form $\mathcal G^i_{<}$.
The invariant descriptor {cite:p}`Zhang_BookChap_NIPS_2018_v31_p4436` is

```math
\mathcal D^i =
\frac{1}{N_c^2}(\mathcal G^i)^{\mathsf T}\mathcal R^i
(\mathcal R^i)^{\mathsf T}\mathcal G^i_{<}.
```

The directional dot products in $\mathcal R^i(\mathcal R^i)^{\mathsf T}$ encode angles.
The fitting network receives $M A$ features per atom. The 4 Å example uses $16\times 4=64$.
The three directional columns of $(\mathcal G^i)^{\mathsf T}\mathcal R^i/N_c$ form the [rotation basis](../outputs/tensor.md#how-the-tensors-rotate).
For [shared type embeddings](type-embeddings.md), use [DPA-1](dpa1.md) with `attn_layer` set to zero.

## Model compression

Check [which programs use the embedding tables](../../freeze/compress.md#choose-a-compatible-model) before timing inference.
When using the tables in a portable model, compare predictions with the checkpoint near the shortest expected distance.

The equations adapt Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
