# Descriptor test patterns

Extend the closest case that can expose the proposed failure. Make each comparison answer a separate question.

## Does the definition survive serialization?

Use a deterministic model and nontrivial statistics. Restore the portable record through the descriptor registry and compare features, optional fields, type order and output dimensions. For example, run this in a NumPy installation.

```python
import numpy as np
from deepmd.dpmodel.descriptor.base_descriptor import BaseDescriptor

descriptor = BaseDescriptor(type="se_e2_r", rcut=4.0, rcut_smth=0.5, sel=[2], seed=19)
coord = np.array([[[0.0, 0.0, 0.0], [1.2, 0.3, 0.0]]])
atype = np.zeros((1, 2), dtype=np.int64)
nlist = np.array([[[1, -1], [0, -1]]], dtype=np.int64)
descriptor.davg[...] = 0.2
descriptor.dstd[...] = 1.5
restored = BaseDescriptor.deserialize(descriptor.serialize())
expected = descriptor(coord, atype, nlist)[0]
actual = restored(coord, atype, nlist)[0]
assert actual.shape == (1, 2, descriptor.get_dim_out())
np.testing.assert_array_equal(actual, expected)
```

See `source/tests/common/dpmodel/test_descriptor_se_r.py` for the shared neighbor fixture. For a runtime comparison, use the same record with the PyTorch class and match every available field using the project's precision-specific tolerances. See `source/tests/pt_expt/descriptor/test_se_r.py`.

## Does the model represent the intended physics?

Extend `descriptor_cases` in `source/tests/universal/common/cases/descriptor/descriptor.py` for shared parameter cases. Check their consumers in `source/tests/universal/dpmodel/descriptor/test_descriptor.py` and `source/tests/universal/pt_expt/descriptor/test_descriptor.py`.

Choose a case that stresses the definition. Exchange identical atoms and invert the permutation on local outputs. Rotate coordinates and the cell together, comparing invariant scalars and rotated vectors. Place one image just inside and just outside the cutoff. For a finite selection, test more candidates than slots. For a full graph, verify the additional neighbor contributes. Inspect the actual neighbor identities before comparing energies.

Use energy differences to check a force component away from a selection tie. For training, [isolate the force loss](../../debug-gradient-flow/SKILL.md) and compare parameter gradients. Record the precision and step size.

## Does the runtime consume the same model?

Exercise the normal configuration and model factory. Compare individual frames and a batch with different valid atom counts where supported. When tracing changes, run the traced module on a second input. When export changes, freeze and reload the requested artifact with the public evaluator. Verify the selected head, physical outputs and order on the target device. Record skips separately.
