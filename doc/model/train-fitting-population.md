# Atomic electron populations

Predict the number of electrons in each spin channel of every atom.
See the {ref}`DeepPopulation paper <cite-deeppopulation>` for an application
to small-polaron transport. From the source directory, train and test
the [titanium dioxide model](../../examples/population/train/input_torch.json).

```bash
cd examples/population/train
dp train input_torch.json
dp test -m model.ckpt.pt -s ../data -d sample
```

This checks the training data. Use a separate system to measure prediction
errors on unseen frames. The test reports MAE and RMSE over both channels
of the included atoms. Each row of `sample.population.out` gives the
reference α and β values followed by the predicted α and β values.

## Data format

Store `atomic_population.npy` in each `set.*` directory with shape `(nframes, natoms, 2)`. The last dimension holds the $\alpha$ and $\beta$ populations in that order. Keep atoms in coordinate order. The titanium dioxide example sets `numb_aparam` to 1 and supplies one value per atom in `aparam.npy`.

## Fitting network and loss

The `population` fitting network predicts two channels per atom. Use `population` for the loss as well. For atom $i$, let $\sigma_i=(n_{i\alpha}, n_{i\beta})$ be the channel populations and $s_i=n_{i\alpha}-n_{i\beta}$ their difference. Each frame has totals $N_\alpha=\sum_i n_{i\alpha}$, $N_\beta=\sum_i n_{i\beta}$ and $S=\sum_i s_i$. Exclude virtual and masked atoms from these sums.

For one frame with $N$ contributing atoms, the absolute-error objective is

```math
\mathcal{L} =
\lambda_\alpha |\Delta N_\alpha| + \lambda_\beta |\Delta N_\beta|
+ \lambda_S |\Delta S|
+ \frac{1}{N}\sum_i\left(\lambda_s |\Delta s_i|+
\lambda_\sigma \|\Delta \sigma_i\|_1\right).
```

Here $\Delta$ denotes prediction minus reference. The prefactor suffixes `pop_alpha_total`, `pop_beta_total`, `spin_total`, `spin` and `pop` correspond to the five terms in order. `start_pref_*` and `limit_pref_*` specify their initial and limiting weights. The `loss_func` field accepts `mae`, `smooth_mae` or `rmse`.

```json
{
  "model": {
    "fitting_net": {
      "type": "population",
      "numb_aparam": 1
    }
  },
  "loss": {
    "type": "population",
    "start_pref_spin": 1,
    "limit_pref_spin": 1,
    "start_pref_spin_total": 1,
    "limit_pref_spin_total": 1,
    "start_pref_pop": 1000,
    "limit_pref_pop": 1,
    "start_pref_pop_alpha_total": 1,
    "limit_pref_pop_alpha_total": 1,
    "start_pref_pop_beta_total": 1,
    "limit_pref_pop_beta_total": 1,
    "loss_func": "mae",
    "metric": [
      "mae"
    ]
  }
}
```

## Predict populations

Use the [Python input conventions](../inference/python.md) for coordinates,
cells and atom types. For the titanium dioxide model, pass `aparam` with
shape `(nframes, natoms, 1)`. Omit it for a model without atomic parameters.

```python
from pathlib import Path

import numpy as np

from deepmd.infer.deep_population import DeepPopulation

data = Path("../data/set.000")
atype = np.loadtxt(data.parent / "type.raw", dtype=int)
coord = np.load(data / "coord.npy")
cell = np.load(data / "box.npy")
aparam = np.load(data / "aparam.npy")[..., None]
with DeepPopulation("model.ckpt.pt") as model:
    (population,) = model.eval(coord, cell, atype, aparam=aparam)
```

The returned tuple contains one array with shape `(nframes, natoms, 2)`
in the original atom order, `(50, 288, 2)` in this example. The last axis
follows the α, β label order.
