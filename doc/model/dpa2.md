# Descriptor DPA-2 {{ tensorflow_icon }} {{ pytorch_icon }} {{ jax_icon }} {{ paddle_icon }} {{ dpmodel_icon }}

> [!NOTE]
> **Supported backends**: TensorFlow 2 {{ tensorflow_icon }}, PyTorch-TorchScript and
> PyTorch-Exportable {{ pytorch_icon }}, JAX {{ jax_icon }}, Paddle
> {{ paddle_icon }}, DP {{ dpmodel_icon }}

The DPA-2 model implementation. See [DPA-2 paper](https://doi.org/10.1038/s41524-024-01493-2) for more details.

Training example: `examples/water/dpa2/input_torch_medium.json`, see [README](../../examples/water/dpa2/README.md) for inputs in different levels.

## Theory

DPA-2 is an attention-based descriptor architecture proposed for large atomic models (LAMs); see the [DPA-2 paper](https://doi.org/10.1038/s41524-024-01493-2).

At a high level, DPA-2 builds local representations with three coupled channels (paper notation):

- **Single-atom channel** $\mathbf{f}_\alpha$
- **Rotationally invariant pair channel** $\mathbf{g}_{\alpha\beta}$
- **Rotationally equivariant pair channel** $\mathbf{h}_{\alpha\beta}$

for neighbors $\beta\in\mathcal{N}(\alpha)$ within cutoffs.

### Descriptor pipeline

The descriptor follows two main stages:

1. **repinit (representation initializer)**
   - Initializes and fuses type and geometry information from local environments.
1. **repformer (representation transformer)**
   - Stacked message-passing layers that update $\mathbf{f}$, $\mathbf{g}$, and per-atom representations $\mathbf{h}$ through convolution/symmetrization/MLP and attention-style interactions.

The final descriptor is formed from learned single-atom representations and then passed to downstream fitting/model components.

### Message-passing intuition

DPA-2 updates local features layer-by-layer with residual connections. Conceptually, each layer performs neighborhood aggregation using geometry-conditioned interactions:

```math
\mathbf{h}_\alpha^{(l+1)} = \mathbf{h}_\alpha^{(l)} + \mathrm{MP}^{(l)}\left(\mathbf{h}_\alpha^{(l)}, \{\mathbf{h}_\beta^{(l)}\}_{\beta\in\mathcal{N}(\alpha)}, \{\mathbf{g}_{\alpha\beta}\}_{\beta\in\mathcal{N}(\alpha)}\right)
```

where $\mathrm{MP}^{(l)}$ denotes the layer-specific message-passing operator.

### Physical properties

Consistent with the DPA-2 design goals in the paper, the model family is built to satisfy:

1. **Translational invariance** (depends on relative coordinates)
1. **Rotational and permutational symmetry requirements**
1. **Conservative formulation** when used in energy models (forces/virials from energy gradients)
1. **Smoothness up to second-order derivatives**

### Multi-task training context

DPA-2 is designed for multi-task pre-training with a shared descriptor and task-specific downstream heads. See [Multi-task training](../train/multi-task-training.md) for workflow details.

## Requirements of installation {{ pytorch_icon }}

If one wants to run the DPA-2 model on LAMMPS, the customized OP library for the Python interface must be installed when [freezing the model](../freeze/freeze.md).

The customized OP library for the Python interface is installed by default when building DeePMD-kit from source.

If one runs LAMMPS with MPI, the customized OP library for the C++ interface should be compiled against the same MPI library as the runtime MPI.
If one runs LAMMPS with MPI and CUDA devices, it is recommended to compile the customized OP library for the C++ interface with a [CUDA-Aware MPI](https://developer.nvidia.com/mpi-solutions-gpus) library and CUDA,
otherwise the communication between GPU cards falls back to the slower CPU implementation.

## Limitations of the JAX backend with LAMMPS {{ jax_icon }}

When using the JAX backend, 2 or more MPI ranks are not supported. One must set `map` to `yes` using the [`atom_modify`](https://docs.lammps.org/atom_modify.html) command.

```lammps
atom_modify map yes
```

See the example `examples/water/lmp/jax_dpa.lammps`.

## Data format

DPA-2 supports both the [standard data format](../data/system.md) and the [mixed type data format](../data/system.md#mixed-type).

## Type embedding

Type embedding is within this descriptor with the {ref}`tebd_dim <model[standard]/descriptor[dpa2]/tebd_dim>` argument.

## Model compression

Model compression is supported when {ref}`repinit/tebd_input_mode <model[standard]/descriptor[dpa2]/repinit/tebd_input_mode>` is `strip`.

- If {ref}`repinit/attn_layer <model[standard]/descriptor[dpa2]/repinit/attn_layer>` is `0`, both the type embedding and geometric parts inside `repinit` are compressed.
- If `repinit/attn_layer` is not `0`, only the type embedding tables are compressed and the geometric attention layers remain as neural networks.

An example is given in `examples/water/dpa2/input_torch_compressible.json`.
For PyTorch Exportable, compression stores the tables in the model file.
The exported DPA-2 program still evaluates the original network.

## Neighbor selection in PyTorch Exportable {{ pytorch_icon }}

For an uncompressed DPA-2 energy model without spin, PyTorch Exportable
defaults to a graph for training, checkpoint inference and freezing when
`repinit.use_three_body` is `false`, `repinit.tebd_input_mode` is
`"concat"` or `"strip"`, and `set_davg_zero` is `true` in both `repinit`
and `repformer`. The `input_torch_medium.json` example enables three-body
interactions and uses a fixed-size neighbor list.

The graph includes every neighbor inside each block's cutoff. The
`repformer` block still uses `nsel` to normalize smooth attention as
neighbors cross the cutoff. A fixed-size list keeps at most `nsel`
neighbors per atom in each block. If either block exceeds its limit,
truncation can change energies, forces and virials.

When comparing the two formats, use the total virial. The per-atom
contributions can differ even for identical neighborhoods.

On CPU and CUDA, the default `--lower-kind auto` selects the graph when
available. Without a filename extension, the command writes `model.pt2` for
a graph and `model.pte` for a fixed-size list.

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model
```

Use `--lower-kind graph` to require a graph or `--lower-kind nlist` to
select a fixed-size list even when a graph is available. For example, to
use a fixed-size list with LAMMPS, specify the `.pt2` extension.

```bash
dp --pt-expt freeze -c model.ckpt.pt -o model.pt2 --lower-kind nlist
```

For multi-rank LAMMPS, freeze to `.pt2` without `--single-rank` so the model
can exchange atomic features between ranks. With graph input, choose a
domain decomposition in which each rank has at least one owned or ghost
atom.
