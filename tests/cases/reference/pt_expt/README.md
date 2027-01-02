# Bounded hybrid checkpoints

Both C–N checkpoints were written by `pt_expt` at
`ff78ea25652927d55a888ba6c433073aba02a125` with PyTorch 2.13.0 on CPU.
SE-A and DPA-1 have cutoffs of 6 and 4 Å. A nonzero radial mean makes an
occupied neighbor slot beyond 4 Å distinguishable from an empty slot.

- `hybrid.pt` is the untrained model with prescribed radial means.
- `trained.pt` is a complete checkpoint after one update from scratch.
  Its training labels come from `hybrid.pt`. Training estimates its own
  normalization statistics.
- `trained.npz` contains the inputs and predictions of `trained.pt` in
  frame order. The arrays are `coord` (5, 2, 3) and `box` (5, 9) in Å,
  `atype` (2,) for C then N, `energy` (5, 1) in eV, `force` (5, 2, 3)
  in eV/Å and `virial` (5, 9) in eV. Cells and virials use row-major order.

## Reproduce the reference values

Copy only `hybrid.pt` into an empty directory. Run both blocks there in
one Python process with the reference revision, `DEVICE=cpu` and
`OMP_NUM_THREADS=1`. The first checks the saved initialization and
evaluates the five dimers used by `test_pt_expt_hybrid_predictions`.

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

coord = np.zeros((5, 2, 3))
coord[:, 1, 0] = [1.25, 3.999999, 4.0, 4.000001, 5.0]
atype = np.array([0, 1], dtype=np.int32)
potential = DeepPot("hybrid.pt", auto_batch_size=False, nlist_backend="native")
energy, force, virial = potential.eval(coord, None, atype)
print(energy[:, 0].tolist(), force[:, 1, 0].tolist(), virial[:, 0].tolist())
```

The second block makes the two constructor defaults explicit in the
training input. A 24 Å cube keeps periodic images outside both cutoffs.
The xx virial equals the N atom's x force times the separation.

```python
import json
from pathlib import Path
from shutil import copyfile

from deepmd.main import main

data = Path("data/set.000")
data.mkdir(parents=True)
Path("data/type.raw").write_text("0 1\n")
Path("data/type_map.raw").write_text("C N\n")
box = np.tile(24 * np.eye(3).reshape(1, 9), (5, 1))
np.save(data / "coord", coord.reshape(5, 6))
np.save(data / "box", box)
np.save(data / "energy", energy[:, 0])
np.save(data / "force", force.reshape(5, 6))
np.save(data / "virial", virial)

se, dpa = params["descriptor"]["list"]
se["type_one_side"] = True
dpa["smooth_type_embedding"] = True
config = {
    "model": params,
    "learning_rate": {
        "type": "exp",
        "start_lr": 0.001,
        "stop_lr": 3.51e-8,
        "decay_steps": 5000,
    },
    "loss": {
        "type": "ener",
        "start_pref_e": 0.02,
        "limit_pref_e": 1,
        "start_pref_f": 1000,
        "limit_pref_f": 1,
        "start_pref_v": 0,
        "limit_pref_v": 0,
    },
    "training": {
        "training_data": {"systems": ["data"], "batch_size": 5},
        "numb_steps": 1,
        "seed": 10,
        "disp_freq": 1,
        "save_freq": 1,
    },
}
Path("input.json").write_text(json.dumps(config))
torch.manual_seed(123)
main(["--pt-expt", "train", "input.json"])
copyfile("model.ckpt-1.pt", "trained.pt")
trained = DeepPot("trained.pt", auto_batch_size=False, nlist_backend="native")
energy, force, virial = trained.eval(coord, box, atype)
np.savez(
    "trained.npz",
    coord=coord,
    box=box,
    atype=atype,
    energy=energy,
    force=force,
    virial=virial,
)
```
