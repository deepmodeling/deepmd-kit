# Descriptor contract

Use `deepmd/dpmodel/descriptor/make_base_descriptor.py` for the current interface. The NumPy and PyTorch descriptor registries use the same contract. Check the neighboring model before adding a capability.

## Geometry and fitting features

For a ranked neighbor list, `call` receives extended coordinates, extended types and a neighbor index array with shape `(nframes, nloc, nnei)`. Local centers occupy the first `nloc` rows. A valid entry indexes an extended atom. A vacant slot uses `-1`. Keep the vacancy mask through the gather, normalization and exclusion steps. In a nonlinear embedding network, evaluating an input of zero and dropping that slot can give different results.

Return `(descriptor, rot_mat, g2, h2, sw)`. The first array has shape `(nframes, nloc, get_dim_out())`. Use `None` for unavailable optional fields. Check the fitting network's rotation dimension independently of the scalar width. For message passing, map images to the owner supplying their features and account for communication across partitions.

A graph implementation provides `call_graph` returning `GraphFeatures`. Its `invariant` field uses a single node axis. The optional fitting rotation, site energy and Cartesian vector channels have distinct meanings. Declare whether full neighborhoods are required, whether graph evaluation is selected and whether the implementation supports export. A descriptor that needs all neighbors must never silently truncate to a finite list.

## Shared array operations

Choose the namespace from a live input and allocate on its device. For example, an accumulator for scalar features can be initialized as follows.

```python
import array_api_compat

xp = array_api_compat.array_namespace(coord_ext)
features = xp.zeros(
    (nframes, nloc, width),
    dtype=coord_ext.dtype,
    device=array_api_compat.device(coord_ext),
)
```

Use the descriptor's working precision for internal arithmetic and the required interface precision for outputs. Preserve derivatives by keeping NumPy conversion at the serialization boundary. Use shape-preserving masks where the operation needs a fixed neighbor axis. Make a padded distance safe before taking its reciprocal.

Reuse `deepmd/dpmodel/neighbor/env_mat.py` for the environment matrix, `neighbor/exclusions.py` for pair masks, `nn/network.py` for embedding layers and `stats/env_mat.py` for environment statistics. Check that the statistics have the same element and slot order used in the forward pass. Include a zero-width type block if the descriptor allows it.

## Persistent state and gradients

In the portable record, preserve the descriptor type, version, configuration, element order, child networks and numerical state. See `DescrptSeR.serialize` and `deserialize` for version validation and the `@variables` dictionary. An initialization seed cannot recover learned weights. When changing the type map, move type-dependent parameters, statistics and exclusions together.

In `deepmd/pt_expt/common.py`, `torch_module` binds the shared call to the module interface. Numerical arrays may become buffers. Inspect `named_parameters()`, `named_buffers()` and `state_dict()` on a constructed instance. Check that each learned array reaches the optimizer and each statistic follows the module across devices. See `deepmd/pt_expt/descriptor/dpa4c.py` for trainable arrays outside ordinary layers. Register a specialized child converter only where generic conversion does not implement the required behavior.

For a shared descriptor, compare the parameter objects held by each branch. Equal initial values can hide two independently trained copies. After restoring a checkpoint, compare the next update on the same batch.
