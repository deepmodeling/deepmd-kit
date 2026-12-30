# Type embedding

A type embedding represents each chemical species by a vector. This lets several species share a descriptor network and a fitting network.

## Theory

Usually, when the type embedding approach is not enabled, for a system with multiple chemical species ($|\{\alpha_i\}| > 1$), parameters of the embedding network $\mathcal{N}_{e,\{2,3\}}$ are as follows chemical-species-wise:

```math
    (\mathcal{G}^i)_j = \mathcal{N}^{\alpha_i, \alpha_j}_{e,2}(s(r_{ij})) \quad \mathrm{or}\quad
    (\mathcal{G}^i)_j = \mathcal{N}^{ \alpha_j}_{e,2}(s(r_{ij})),
```

```math
    (\mathcal{G}^i)_{jk} =\mathcal{N}^{\alpha_j, \alpha_k}_{e,3}((\theta_i)_{jk}).
```

Thus, there will be $N_t^2$ or $N_t$ embedding networks where $N_t$ is the number of chemical species.
To improve the performance of matrix operations, $n(i)$ is divided into blocks of different chemical species.
Each matrix with a dimension of $N_c$ is divided into corresponding blocks, and each block is padded to $N_c^{\alpha_j}$ separately.
The limitation of this approach is that when there are large numbers of chemical species, the number of embedding networks will increase, requiring large memory and decreasing computing efficiency.

Similar to the embedding networks, if the type embedding approach is not used, the fitting network parameters are chemical-species-wise, and there are $N_t$ sets of fitting network parameters.
For performance, atoms are sorted by their chemical species $\alpha_i$ in advance.
Take an example, the atomic energy $E_i$ is represented as follows:

```math
E_i=\mathcal{F}_0^{\alpha_i}(\mathcal{D}^i).
```

To reduce the number of NN parameters and improve computing efficiency when there are large numbers of chemical species,
the type embedding $\mathcal{A}$ is introduced, represented as a NN function $\mathcal{N}_t$ of the atomic type $\alpha$:

```math
    \mathcal{A}^i = \mathcal{N}_t\big( \text{one hot}(\alpha_i) \big),
```

where $\alpha_i$ is converted to a one-hot vector representing the chemical species before feeding to the NN.
The type embeddings of central and neighboring atoms $\mathcal{A}^i$ and $\mathcal{A}^j$ are added as an extra input of the embedding network $\mathcal{N}_{e,\{2,3\}}$:

```math
    (\mathcal{G}^i)_j = \mathcal{N}_{e,2}(\{s(r_{ij}), \mathcal{A}^i, \mathcal{A}^j\})  \quad \mathrm{or}\quad
    (\mathcal{G}^i)_j = \mathcal{N}_{e,2}(\{s(r_{ij}), \mathcal{A}^j\}) ,
```

```math
    (\mathcal{G}^i)_{jk} =\mathcal{N}_{e,3}(\{(\theta_i)_{jk}, \mathcal{A}^j, \mathcal{A}^k\}).
```

In fitting networks, the type embedding is inserted into the input of the fitting networks:

```math
E_i=\mathcal{F}_0(\{\mathcal{D}^i, \mathcal{A}^i\}).
```

In this way, all chemical species share the same network parameters through the type embedding.[^1]

## Configuration

Configure type embedding inside the descriptor. For two-body embeddings, use [`se_atten`](train-se-atten.md#type-embedding) with `attn_layer` set to `0`. For three-body embeddings, use [`se_e3_tebd`](train-se-e3-tebd.md).
