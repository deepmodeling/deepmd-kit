# Fit frame properties or a density of states

For either example, run the preparation block in
`dp skills read deepmd-properties` in a fresh directory. With `dp test -a`,
provide site labels for the atomic comparison. Frame errors require
separate frame labels. The atomic comparison includes
real sites with valid model outputs. Use the same Boolean mask on
predictions and references for a comparison in Python.

## Fit a scalar or several independent scalar columns

Use `property` when rotating a frame leaves each target unchanged.
The example fits a gap in eV. Set `property_name` to the filename stem
(`gap` for `gap.npy`) and `task_dim` to the number of columns K. Store
frame targets with shape `(F, K)`, including the final axis for K = 1.
Keep units and column order consistent across systems.

With `intensive: true`, the prediction averages the included site
contributions. With `intensive: false` (default), it sums them. Give
the actual frame target in both cases. For example, use a mean for a
gap and a sum for a total electron count. Every column uses the same
reduction. Fitting orbital energies and a gap as three columns imposes
no exact relation between them.

### Prepare the scalar labels and input

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

np.save("molecule/set.000/gap.npy", [[4.5], [4.3]])
config = json.loads(Path("base.json").read_text())
config["model"]["fitting_net"] = {
    "type": "property", "property_name": "gap", "task_dim": 1,
    "intensive": True, "neuron": [16, 16], "seed": 2,
}
config["loss"] = {"type": "property"}
Path("property.json").write_text(json.dumps(config, indent=2))
PY
```

### Check the scalar prediction

```bash
dp train property.json &&
dp test -m model.ckpt-2.pt -s molecule -d check &&
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

xyz = np.load("molecule/set.000/coord.npy").reshape(2, 3, 3)
frames = AtomicFrames(xyz, [0, 1, 1], type_map=("O", "H"))
with infer.open_session("model.ckpt-2.pt") as session:
    result = session.predict(frames, outputs=("gap", "atom_gap"))
    gap, sites = result["gap"], result["atom_gap"]
    assert result.valid("atom_gap").all()
    print(gap.shape, sites.shape)
    np.testing.assert_allclose(gap, sites.mean(axis=1), rtol=1e-6, atol=1e-7)
PY
```

Expect shapes `(2, 1)` and `(2, 3, 1)`. In `check.property.out`,
check that frames 0 and 1 pair the labels 4.5 and 4.3 with their
predictions. For a mean over selected atoms, use `result.valid("atom_gap")`.
For a masked mean divide the included sum by the included count in
each frame. Check that the count is positive before interpreting it.

The loss supervises frame values. The decomposition into site values
need not match a separate partition of the observable. Use `dp test -a`
only with independent atomic references such as `atom_gap.npy` of shape
`(F, N, K)`. Check
`check.aproperty.out` for the site rows marked `compared`.

For extensive properties, training divides both prediction and reference
by the included atom count. The `dp test` comparison uses frame totals.
With frame labels, `distinguish_types` fits an offset per element by
default. Set it to false for a common offset. Both choices share the
residual scale across elements for each component. The default objective
`smooth_mae` uses a quadratic penalty near zero and a linear one above
`loss.beta` (default 1). Other `loss.loss_func` choices are `mae`, `mse`,
`rmse` and `mape`. The `mape` denominator vanishes at a label of −0.001
after any atom-count normalization. Use `mae` if labels can approach
this value. Set `loss.metric` to
`["mae", "rmse"]` to track both errors.

## Fit an electronic density of states

A DOS model predicts values at B fixed energy bins. Choose a common
energy reference, spacing, broadening and bin order. For example, shift
the Fermi energy to zero before interpolating onto the common grid.
Save the energy axis separately for plotting. Set `numb_dos` to B.

Store total spectra in `dos.npy` with shape `(F, B)` and site spectra in
`atom_dos.npy` with shape `(F, N, B)`, usually in states per eV. Check
that the site projections sum to the total at each bin before supervising
both. The example uses B = 4.

```bash
python - <<'PY' &&
import json
from pathlib import Path
import numpy as np

data = Path("molecule/set.000")
sites = np.array([
    [[1., 2., 1., 0.], [0., 0., 1., 1.], [0., 0., 1., 1.]],
    [[1., 2., 1., 0.], [0., 0., 0.9, 1.1], [0., 0., 1., 1.]],
])
np.save(data / "atom_dos.npy", sites)
np.save(data / "dos.npy", sites.sum(axis=1))
config = json.loads(Path("base.json").read_text())
config["model"]["fitting_net"] = {
    "type": "dos", "numb_dos": 4, "neuron": [16, 16], "seed": 2,
}
config["loss"] = {
    "type": "dos", "start_pref_dos": 1, "limit_pref_dos": 1,
    "start_pref_ados": 1, "limit_pref_ados": 1,
}
Path("dos.json").write_text(json.dumps(config, indent=2))
PY
dp train dos.json &&
dp test -m model.ckpt-2.pt -s molecule -a -d check &&
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

xyz = np.load("molecule/set.000/coord.npy").reshape(2, 3, 3)
frames = AtomicFrames(xyz, [0, 1, 1], type_map=("O", "H"))
with infer.open_session("model.ckpt-2.pt") as session:
    result = session.predict(frames, outputs=("dos", "atom_dos"))
    total, sites = result["dos"], result["atom_dos"]
    assert result.valid("atom_dos").all()
    print(total.shape, sites.shape)
    assert np.isfinite(total).all() and np.isfinite(sites).all()
    np.testing.assert_allclose(total, sites.sum(axis=1), rtol=1e-6, atol=1e-7)
PY
```

Expect `(2, 4)` and `(2, 3, 4)`. The two rows in `check.dos.out` pair
four labels from `dos.npy` with predictions for each frame. Adding `-a`
requires `atom_dos.npy` and writes six atom rows in `check.ados.out`.
With only site labels, inspect the atomic errors and the rows marked
`compared`. For per-atom frame DOS errors, `dp test` divides by the number
of real atoms in the frame.

Choose loss terms by setting `start_pref_*` and `limit_pref_*`.
Only the atomic term `ados` is active by default. For total-only
training, set both `ados` weights to zero and both `dos` weights to one.
The optional `cdf` and `acdf` terms use running bin sums of the same
total and site spectra. No energy spacing enters those sums. Multiply
by the bin spacing for a rectangular integration on a uniform grid.
The global training objective compares totals, while its RMSE diagnostic
divides each residual by that frame's atom count.
