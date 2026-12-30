# Fit spin-resolved electron populations

Store `atomic_population.npy` in each `set.*` directory, with shape
`(F, N, 2)`. Keep the coordinate order and store the α population first
and the β population second, both in electrons. Use one population
analysis and the same core-electron convention for every system. The
difference α − β gives the spin population. For a model of energies
and forces conditioned on spin vectors, read `dp skills read deepmd-interactions`.

## Run a two-channel example

Run the preparation block in `dp skills read deepmd-properties` first.

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

np.save("molecule/set.000/atomic_population.npy", [
    [[4.4, 4.4], [0.3, 0.3], [0.3, 0.3]],
    [[4.3, 4.4], [0.4, 0.3], [0.3, 0.3]],
])
config = json.loads(Path("base.json").read_text())
config["model"]["fitting_net"] = {
    "type": "population", "neuron": [16, 16], "seed": 2,
}
config["loss"] = {"type": "population", "loss_func": "mae"}
Path("population.json").write_text(json.dumps(config, indent=2))
PY
dp train population.json
dp test -m model.ckpt-2.pt -s molecule -n 1 -d check
```

Each of the three data rows in `check.population.out` contains the
reference α and β values followed by both predictions. The test pools
both channels over included atoms. Compare the channels separately
if cancellation in their difference could hide an error.

## Check local and total populations

```bash
python - <<'PY'
import numpy as np
from deepmd.infer import DeepPopulation

xyz = np.load("molecule/set.000/coord.npy").reshape(2, 3, 3)
ref = np.load("molecule/set.000/atomic_population.npy")
with DeepPopulation("model.ckpt-2.pt") as model:
    result = model.predict(xyz, None, [0, 1, 1], atomic=True)
    pop = result["population"]
    valid = result["mask"][..., 0].astype(bool)
    assert pop.shape == ref.shape == (2, 3, 2)
    assert valid.all() and np.isfinite(pop).all()
    spin = pop[..., 0] - pop[..., 1]
    print(spin)
    print("Channel total errors", np.where(valid[..., None], pop - ref, 0).sum(axis=1))
PY
```

The reference totals in both frames are five electrons in each channel.
The second frame has opposite local spin populations on two atoms. The
total spin alone cannot detect these. With exclusions, compare the same
included subset on both sides and skip frames with no included atoms.
The tuple interface `(pop,) = model.eval(xyz, None, types)` retains the
atom axis for either value of `atomic`.

For a model with `model.fitting_net.numb_aparam` set to K, supply
`aparam.npy` with shape `(F, N, K)` and pass those same inputs as
`aparam=...` to the prediction call. A scalar per atom still needs
the last axis. These are conditioning inputs, separate from the two
population targets.

## Choose the loss terms

All five terms derive from the same labels. Each starts and ends with
weight 1 by default. Set both `start_pref_*` and `limit_pref_*` for
any term whose weight should change. For example, use
`"start_pref_spin_total": 0, "limit_pref_spin_total": 0` to disable
the total spin term. Keep at least one term active.

| Suffix            | Quantity compared  |
| ----------------- | ------------------ |
| `pop`             | Site α and β       |
| `spin`            | Site α − β         |
| `pop_alpha_total` | Frame sum of α     |
| `pop_beta_total`  | Frame sum of β     |
| `spin_total`      | Frame sum of α − β |

For `loss_func` set to `mae` or `smooth_mae` (default), each term sums
component errors over the batch. For `rmse`, each term uses the number
of observed components times their RMSE. Only the two atomic terms are
divided by the mean number of included atoms per labeled frame.

Set `"metric": ["mae", "rmse"]` to report unweighted site errors pooled
over both population channels. Check electron counts and nonnegativity
separately. The loss does not enforce exact conservation.
