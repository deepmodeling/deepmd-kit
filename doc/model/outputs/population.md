# Fit atomic electron populations

DeepPopulation predicts the number of electrons in the $\alpha$ and
$\beta$ channels of each atom. Their difference gives the local spin
population used in studies of polaron transport
{cite:p}`Ahart_2026_DeepPolaron`. For energies and magnetic forces as
functions of spin vectors, see [spin energy](spin.md).

## Prepare the two channels

Set `model.fitting_net.type` and `loss.type` to `population`. In each
`set.*` directory provide `atomic_population.npy` with shape
`(nframes, natoms, 2)` in coordinate order. Store $\alpha$ first and
$\beta$ second, in electrons. Use the same population analysis for all
reference calculations.

The titanium dioxide example uses `type_map` ordered as `Ti`, `O` and
`numb_aparam` set to 1. It needs one additional input per atom in
`aparam.npy` for both training and prediction. In each of the 50 frames,
the marker is 1 at titanium atom 75 (zero-based) and 0 elsewhere. This
site also has the largest $\alpha-\beta$ population. For a new system,
provide the marker independently of the labels you want to predict.

## Choose local and total constraints

Let $\sigma_i=(n_{i\alpha},n_{i\beta})$ and
$s_i=n_{i\alpha}-n_{i\beta}$. The model forms totals over included atoms
in each frame. The labels for all five loss terms come from the same pair
of channels.

| Prefactor suffix  | Target                        |
| ----------------- | ----------------------------- |
| `pop`             | Both components of $\sigma_i$ |
| `spin`            | $s_i$                         |
| `pop_alpha_total` | $N_\alpha=\sum_i n_{i\alpha}$ |
| `pop_beta_total`  | $N_\beta=\sum_i n_{i\beta}$   |
| `spin_total`      | $S=\sum_i s_i$                |

All five terms have unit weight by default. To omit a term, set both
`start_pref_*` and `limit_pref_*` to zero. See the [loss weight schedule](energy.md#loss).

The total terms penalize errors that accumulate across sites. The atomic terms
can detect errors that cancel in the sum. None of the terms enforces
exact conservation. For one frame of $N$ included atoms, `loss_func`
set to `mae` gives the following objective, where $\Delta$ denotes
prediction minus reference and each $\lambda$ is the weight of its term.

```math
L = \frac{1}{N}\sum_i\left(
\lambda_{\rm pop}\|\Delta\sigma_i\|_1+\lambda_{\rm spin}|\Delta s_i|\right)
+\lambda_\alpha|\Delta N_\alpha|+\lambda_\beta|\Delta N_\beta|
+\lambda_S|\Delta S|.
```

For a batch the atomic sums are divided by the mean number of included
atoms per frame. Total errors are summed over frames. Other objectives are
`smooth_mae` and `rmse`. For `rmse` each term with $m$ observed components
uses $m$ times their RMSE in place of the absolute-error sum. The `metric`
list controls the unweighted `mae` and `rmse` diagnostics across the two
channels.

## Check the titanium dioxide example

Run from a fresh copy of the source `examples/` directory. This DPA4C Nano
example checks all 50 training frames. Use an independent system to assess
generalization.

Run the [population fit and test](/examples/properties/population/README.md).

Each row of `population/check.population.out` contains the reference $\alpha$ and
$\beta$ values followed by the predicted $\alpha$ and $\beta$ values.
The example includes all 288 atoms per frame, giving 14,400 pairs of vectors.

## Predict populations

From the same directory, read one frame and restore the parameter axis of
`aparam`.

```python
from pathlib import Path

import numpy as np

from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

data = Path("datasets/tio2/set.000")
types = np.loadtxt(data.parent / "type.raw", dtype=int)
coord = np.load(data / "coord.npy")[:1]
cell = np.load(data / "box.npy")[:1]
aparam = np.load(data / "aparam.npy")[:1, :, None]
frame = AtomicFrames(
    coord.reshape(1, -1, 3),
    types,
    pbc=True,
    cell=cell.reshape(3, 3),
    conditions={"aparam": aparam},
)
with infer.open_session("population/model.ckpt-2.pt") as session:
    result = session.predict(frame, outputs=("population",))
print(result["population"].shape)
```

The result has shape `(nframes, natoms, 2)`, here `(1, 288, 2)`, in the
original atom and channel order. For a model without atomic parameters,
omit `aparam`. Use `result.valid("population")` to select defined rows.
