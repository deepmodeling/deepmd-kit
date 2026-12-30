# Share networks across chemical species

A type embedding gives each atom type a vector that a common network can use to distinguish species.
In [SE-A](train-se-e2-a.md), $T$ types require $T$ neighbor-specific embedding networks or $T^2$ center–neighbor networks.
A shared network instead receives a representation of the species along with the geometry.

| Desired geometric input               | Descriptor and setting                                   |
| ------------------------------------- | -------------------------------------------------------- |
| One neighbor distance at a time       | [DPA-1](train-se-atten.md) with `attn_layer` set to 0.   |
| Neighbor distances with attention     | [DPA-1](train-se-atten.md) with a positive `attn_layer`. |
| A dot product of two neighbor vectors | [SE-T with type embeddings](train-se-e3-tebd.md).        |

## Configure the type information

The usual input to the embedding network is a one-hot vector for the type ID $\alpha_i$ in `type_map` order.
The resulting type vector $T_i$ has `tebd_dim` entries.
For descriptors that support `use_econf_tebd`, enabling it uses electronic configurations as inputs. Supply recognized element symbols in the type map.

```math
T_i=\mathcal N_t(\operatorname{onehot}(\alpha_i)),\qquad
E_i=\mathcal F([\mathcal D^i,T_i]).
```

Here brackets denote concatenation. The energy expression illustrates `concat_output_tebd` enabled, which appends the center's type vector to the invariant features for fitting.
Disabling it removes those extra columns while retaining the type dependence inside the descriptor.

In `concat` mode the embedding network takes geometry and type vectors together.
In `strip` mode a separate type network modulates the geometric embedding.
For DPA-1, `type_one_side` controls whether the pair embedding sees both species or only the neighbor's type.
For the three-body descriptor, both neighbors supply type vectors.

The formulation adapts Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
