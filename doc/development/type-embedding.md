# Atom type embedding

A [type embedding](../model/train-se-e2-a-tebd.md) assigns a vector to each
chemical species. A shared network can use these vectors to distinguish
species without storing a separate network for each pair of types.

## Construct and index the table

[DPA-1](../model/train-se-atten.md) builds the embedding table in
`DescrptDPA1` using `TypeEmbedNet` from `deepmd/dpmodel/nn/type_embed.py`.
The input for each species is a one-hot vector or, with `use_econf_tebd`,
an electronic-configuration vector. The network maps each input to a
vector of length `tebd_dim`.

For a model with `ntypes` species, the padded table has shape
`(ntypes + 1, tebd_dim)`. The first `ntypes` rows follow `type_map` order.
The last row contains zeros. The `take_type_embedding` helper maps negative
placeholder types to that row before gathering. Keep padding separate
from real species when changing the type map.

## Combine geometry and species

Let $i$ index a central atom and $j$ a neighbor. Write $s_{ij}$ for the
radial input and $T_i$ and $T_j$ for their type vectors.
`DescrptDPA1` supports two ways to combine them.

- With `tebd_input_mode: "concat"`, the embedding network takes
  $[s_{ij}, T_j, T_i]$ as its input. Setting `type_one_side` to `true`
  omits $T_i$ from this input.
- With `tebd_input_mode: "strip"`, a radial network produces $R_{ij}$
  and a separate type network supplies a gate $G_{ij}$. The edge feature
  is $R_{ij} + R_{ij} \odot G_{ij}$, where $\odot$ denotes elementwise
  multiplication. The `se_atten_v2` descriptor uses this mode.

With `concat_output_tebd` enabled, the descriptor appends the central
atom's vector $T_i$ to its invariant features before fitting. This option
controls the output independently of `type_one_side`.

## Verify a change

For a mixed-species system, compare the NumPy and PyTorch descriptors
with identical weights. Permute the atoms, undo the permutation on the
outputs and check the per-atom features. Include a masked neighbor and
verify that its placeholder does not contribute. Check gradients with
respect to both the coordinates and the embedding weights.

For the restrictions on tabulating the radial network, see
[DPA-1 model compression](../model/train-se-atten.md#model-compression).
