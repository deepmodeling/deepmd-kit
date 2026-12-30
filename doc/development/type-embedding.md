# Check atom type embeddings

A [type embedding](../model/representations/type-embeddings.md) assigns a vector to
each chemical species. When two calculations agree for one element but
differ for a mixture, check the table order, the order of each pair and
the treatment of virtual atoms.

## Trace the DPA-1 table

[DPA-1](../model/representations/dpa1.md) constructs `TypeEmbedNet` in
`src/python/deepmd/dpmodel/descriptor/dpa1.py`. The input to the network is
a one-hot vector per species or, with `use_econf_tebd`, its electronic
configuration. Each output vector has length `tebd_dim`.

DPA-1 enables padding. For $n$ species the first $n$ rows follow
`type_map` and row $n$ is zero. In `src/python/deepmd/dpmodel/nn/type_embed.py`,
`take_type_embedding` maps negative types to this final row before
gathering. With `type_map` equal to `["O", "H"]`, indices `[1, -1, 0]`
therefore select hydrogen, padding and oxygen, in that order. A zero type
vector alone cannot mask a nonlinear network with a bias. Check neighbor
validity separately.

## Trace one pair

Let $i$ be the center, $j$ the neighbor, $T_i$ and $T_j$ their type
vectors and $s_{ij}$ the radial input. The descriptor combines geometry
and species according to `tebd_input_mode`.

- In `concat` mode the embedding network receives $[s_{ij}, T_j, T_i]$.
  With `type_one_side` enabled, the last vector is omitted.
- In `strip` mode a radial network produces $R_{ij}$ and a separate
  network maps the types to a gate $G_{ij}$. With
  `smooth_type_embedding` enabled, the switch multiplies the gate.
  The edge feature before attention is
  $R_{ij} + R_{ij} \odot G_{ij}$, where $\odot$ denotes elementwise
  multiplication.

In `src/python/deepmd/dpmodel/descriptor/attention.py`, `strip_type_table`
constructs the type gates for DPA-1 and DPA-2. In the two-sided table,
the neighbor index varies fastest. For zero-based type indices $a$ at
the center and $b$ at the neighbor, `strip_type_index` selects $a(n+1)+b$
after mapping virtual types to the padding row. With the example above,
O–H uses row 1 and H–O uses row 3. The one-sided table uses $b$ alone.
Independently, `concat_output_tebd` appends the center vector to the
invariant features passed to the head.

## Test a change

Run the virtual-type checks from the repository root.

```bash
python -m pytest -q -rs tests/python/models/layers/test_type_embedding_virtual.py
```

For changes to pair indexing, compare both orders of an unlike pair
using distinct type vectors. Include a negative type and its explicit
padding index. For a supported change of `type_map`, reorder the atom
types and model state together, then compare outputs for the same
physical atoms. Check the coordinate and embedding gradients if the
table participates in training.
