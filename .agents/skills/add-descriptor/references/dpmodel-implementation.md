# Descriptor contract

Use `deepmd/dpmodel/descriptor/make_base_descriptor.py` for the current interface. The NumPy and PyTorch descriptor registries use the same contract. Check the neighboring model before adding a capability.

## Geometry and fitting features

Both model implementations use `call_graph`. Return `GraphFeatures` with one invariant row per node. Fitting rotations, site energy and Cartesian vectors have distinct meanings. Declare whether the model needs complete cutoff neighborhoods, accepts a ranked selection or requires an intact molecular frame. Declare export capability separately. Test the real model factory as well as the descriptor.

Use `deepmd/dpmodel/neighbor/graph/` for candidate geometry, stable image order, slot selection and ownership. An external list supplies candidates. Preserve the model's selection limit, per-element quotas and exclusion order. For a full neighborhood, capacity is a storage concern and must never truncate the physical neighbors. Do not add a second model forward for fixed-width lists.

An independent descriptor may also accept selected slots through `call`. The neighbor index array has shape `(nframes, nloc, nnei)`. Local centers occupy the first `nloc` rows. Each index selects an extended site or uses `-1` for a vacancy. Keep the vacancy mask through gathering and normalization. In a nonlinear embedding network, evaluating an input of zero and dropping that slot can give different results.

Distinguish centers from sources. A grid point supplies a query row and cannot be a source. An empty neighborhood can still give a valid prediction. Check that changing query coordinates without changing source atoms invalidates the right cached geometry. For message passing, map images to owners and account for cross-partition communication.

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
