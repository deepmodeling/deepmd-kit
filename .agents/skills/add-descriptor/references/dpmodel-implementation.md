# Descriptor contract

Read [BaseDescriptor](../../../../deepmd/dpmodel/descriptor/base_descriptor.py) and the consumer in `deepmd/dpmodel/atomic_model/`. Check the required methods and the meaning of each capability before declaring support.

## Geometry and fitting features

Call the descriptor as `descriptor(graph, atype)` so PyTorch module hooks run. Implement `call_graph` for `NeighborGraph` and a flat array of node types. Return [GraphFeatures](../../../../deepmd/dpmodel/descriptor/features.py) with one invariant row per node. A fitting rotation matrix and Cartesian vector channels serve different consumers. Supply a site energy only when the model defines that contribution.

Distinguish the physical neighborhood from the chosen search and storage layout. Use `deepmd/dpmodel/neighbor/graph/` for image ordering, selection and ownership. A bounded descriptor consumes distance-ranked rows. Test its quotas, exclusion order and vacancy rules with a ranked graph. A full neighborhood must survive a change of storage capacity without losing a neighbor. A molecular model may require an intact frame. Check graph export independently.

The standalone `call` contract takes extended coordinates, types and a neighbor table with shape `(nframes, nloc, nnei)`. Each slot selects an extended site or holds `-1` for a vacancy. Carry the mask through gathering and normalization. A nonlinear embedding of a vacant slot can be nonzero. Confirm that a change to the standalone calculation also reaches model evaluation through `call_graph`.

A grid query supplies a center and cannot be a source. An empty neighborhood can still give a valid prediction. Move only the query points and check that geometry is recomputed. For message passing, account for image ownership and cross-partition communication.

## Shared array operations

Choose the array namespace from a live input and allocate on its device. Use the descriptor's working precision for internal arithmetic and the required interface precision for outputs. Keep NumPy conversion at the serialization boundary. Make padded distances safe before taking reciprocals.

Reuse the geometry, exclusions, network layers and statistics in `deepmd/dpmodel/`. Check that statistics use the same element and slot order as the forward pass. Include a zero-width type block if the descriptor allows it.

## Persistent state and gradients

Declare state where it is created. Use `set_parameter`, `set_buffer` and `module_list` from [the shared bindings](../../../../deepmd/dpmodel/binding.py) for weights, statistics and collections of children. Construct network layers with `layers(self)` and restore them with `layers(cls)`. See `SpeciesSE` in `deepmd/dpmodel/descriptor/se.py` for embedding networks and input statistics. Call submodules directly to preserve hooks and gradient flow.

Preserve the descriptor type, version, configuration, element order, child networks and numerical state in the portable record. Check `DescrptSeR.serialize` and `SpeciesSE.deserialize` together. For a supported type-map change, move type-dependent parameters, statistics and exclusions together.

Inspect `named_parameters()`, `named_buffers()` and `state_dict()` after construction and reload. Check that learned tensors reach the intended optimizer group and statistics follow the module across devices. Compare shared parameter objects by identity. Equal values can hide independently trained copies. Compare the next update after checkpoint restore with an uninterrupted step on the same batch.
