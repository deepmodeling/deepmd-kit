# Descriptor test patterns

Extend the closest case that can expose the proposed failure. Make each comparison answer a separate question.

## Does the definition survive serialization?

Use a deterministic model and nontrivial statistics. Restore the portable record through the descriptor registry and compare features, optional fields, type order and output dimensions. For example, run this with the NumPy reference implementation.

```python
import numpy as np
from deepmd.dpmodel.descriptor import BaseDescriptor
from deepmd.dpmodel.neighbor.graph import build_bounded_graph

descriptor = BaseDescriptor(type="se_e2_r", rcut=4.0, rcut_smth=0.5, sel=[2], seed=19)
coord = np.zeros((1, 4, 3))
coord[0, :, 0] = [0.0, 1.2, 3.0, 5.4]
atype = np.zeros((1, 4), dtype=np.int64)
graph = build_bounded_graph(
    coord,
    atype,
    None,
    descriptor.get_rcut(),
    descriptor.get_nsel(),
    edge_dtype=coord.dtype,
)
descriptor.davg[..., 0] = [0.2, -0.1]
descriptor.dstd[...] = 1.5
restored = BaseDescriptor.deserialize(descriptor.serialize())
expected = descriptor(graph, atype.ravel()).invariant
actual = restored(graph, atype.ravel()).invariant
assert actual.shape == (4, descriptor.get_dim_out())
np.testing.assert_array_equal(actual, expected)

slots = np.array([[[1, 2], [0, 2], [1, 3], [2, -1]]], dtype=np.int64)
reference = descriptor(coord, atype, slots)[0]
np.testing.assert_allclose(actual, reference[0])
```

The atom at 3.0 Å has three candidates and keeps the two nearest. The last atom has a vacancy. The hand-written table checks both cases. Use `build_bounded_graph` here because a full candidate graph need not order neighbors by distance. Nonuniform means make a slot swap observable.

See `source/tests/common/dpmodel/test_descriptor_se_r.py` for the standalone fixture and `source/tests/production/descriptor/descriptor_cases.py` for graph checks with nonuniform statistics, excess neighbors and an isolated atom. Reuse the same weights and the project's precision-specific tolerances.

## Does the model represent the intended physics?

Extend `descriptor_cases` in `source/tests/universal/common/cases/descriptor/descriptor.py` for shared parameter cases. Check their consumers in `source/tests/universal/dpmodel/descriptor/test_descriptor.py` and `source/tests/universal/production/descriptor/test_descriptor.py`.

Choose a case that stresses the definition. Exchange identical atoms and invert the permutation on local outputs. Rotate coordinates and the cell together, comparing invariant scalars and rotated vectors. Place one image just inside and just outside the cutoff. For a finite selection, test more candidates than slots. For a full graph, verify the additional neighbor contributes. Inspect the actual neighbor identities before comparing energies.

Use energy differences to check a force component away from a selection tie. For training, [isolate the force loss](../../debug-gradient-flow/SKILL.md) and compare parameter gradients. Record the precision and step size.

## Does the runtime consume the same model?

Exercise the normal configuration and model factory. Compare individual frames and a batch with different valid atom counts where supported. When tracing changes, run the traced module on a second input. When export changes, freeze and reload the requested artifact with the public evaluator. Verify the selected head, physical outputs and order on the target device. Record skips separately.
