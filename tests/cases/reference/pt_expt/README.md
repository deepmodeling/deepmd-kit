# Bounded hybrid checkpoint

`hybrid.pt` is an untrained C–N model written by `pt_expt` at
`ff78ea25652927d55a888ba6c433073aba02a125` with PyTorch 2.13.0 on CPU.
The SE-A and DPA-1 cutoffs are 6 and 4 Å. Nonzero radial means make both
the first atom's type and an occupied slot outside 4 Å observable.

## Reproduce the predictions

Run the following in this directory with the reference revision and
`DEVICE=cpu`. The checkpoint contains its full architecture and component
seeds. Rebuilding from the definition checks the origin of the weights.
The test uses the saved checkpoint directly to detect changes to its keys.

```python
from copy import deepcopy

import numpy as np
import torch
from deepmd.infer import DeepPot
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.state import ModelState

state = torch.load("hybrid.pt", map_location="cpu", weights_only=True)["model"]
params = state["_extra_state"]["model_params"]
np.random.seed(123)
torch.manual_seed(123)
model = get_model(deepcopy(params)).eval()
with torch.no_grad():
    radial = model.get_descriptor().descrpt_list[1].se_atten.mean[..., 0]
    radial.copy_(torch.arange(4)[None, :] * 0.12 + 0.23)
generated = ModelState(model, params).state_dict()
assert generated.pop("_extra_state") == state.pop("_extra_state")
torch.testing.assert_close(generated, state, rtol=0, atol=0)

coords = np.zeros((5, 2, 3))
coords[:, 1, 0] = [1.25, 3.999999, 4.0, 4.000001, 5.0]
potential = DeepPot("hybrid.pt", auto_batch_size=False, nlist_backend="native")
energy, force, virial = potential.eval(coords, None, np.array([0, 1]))
print(energy[:, 0].tolist(), force[:, 1, 0].tolist(), virial[:, 0].tolist())
```

The values in `test_pt_expt_hybrid_predictions` are energies in eV and
the force on N along x in eV/Å. The xx virial in eV equals the product
of this force and the separation. All transverse components vanish.
