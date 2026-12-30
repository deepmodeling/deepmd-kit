# Choose DPA4C size, range and compression settings

DPA4C gathers a radial amplitude and angular components for each
neighbor, then combines them into rotation-invariant features. One block
sees positions and species inside the cutoff. In a second block the
neighbors send information about their own environments. Use a single
block as a compact baseline and compare a Duo fit if errors depend on
the next coordination shell.

## Select a preset

Choose `dpa4c-<grade>-v20261111` for one block. For two blocks insert
`-duo` before the version, for example `dpa4c-mini-duo-v20261111`.
A Duo model keeps the grade's widths. Nano has one block only in this
catalog. The fitting column lists the width of each of three hidden layers.
For a two-radius trial, replace the preset in `quickstart/dpa4c.json`
with `dpa4c-mini-duo-v20261111` in a fresh copy and set
`model.descriptor.rcut` to `[6.0, 5.0]`.

| Grade | `channels` | `lmax` | `radial_modes` | Fitting width |
| ----- | ---------- | ------ | -------------- | ------------- |
| nano  | 8          | 2      | 0              | 96            |
| mini  | 32         | 2      | 0              | 192           |
| neo   | 64         | 2      | 0              | 256           |
| air   | 64         | 3      | 4              | 256           |
| plus  | 128        | 3      | 4              | 384           |

Compare Neo and Air to change the angular and radial resolution while
keeping the scalar width and fitting widths fixed. Compare a grade with
its Duo counterpart to test the additional exchange. Time the actual
deployment model and check errors for dense and dilute environments.

The version also selects the radial basis and normalization.
`v20260901` offers the five single-block grades with trainable Bessel
frequencies. `v20260911` uses fixed Gaussian centers and includes Duo.
`v20261111` also sets `density_floor` to 8.0 and requests `vacuum_ref`.
The latter takes effect only for an assigned energy bias.

## Compare the preset and explicit input

Use a new directory, run `dp skills example water`, then `cd water`.
Run both commands from that directory, keeping the distinct output names.

```bash
export DEVICE=cpu
dp train quickstart/dpa4c.json
dp train quickstart/dpa4c_explicit.json -o dpa4c_explicit.out.json
```

Read `quickstart/dpa4c_explicit.json` for a complete hand-written input.
Its `model.type` defaults to `standard`. The descriptor is `dpa4c` and
the fitting type is `ener`. Both use `float32`. The fitting uses `silu`,
`resnet_dt` false and widths `[96, 96, 96]`. Specifying just the
descriptor name would give 32 channels, a Bessel basis and a fixed
normalization floor. Set the fitting fields as well when reproducing Nano.

Check that the expanded definitions agree and compare the same frame
after two seeded CPU updates. The arrays are total energy, forces and
virial, in that order.

```bash
python - <<'PY'
import json
from pathlib import Path

import numpy as np
from deepmd.infer import DeepPot

preset = json.loads(Path("out.json").read_text())["model"]
explicit = json.loads(Path("dpa4c_explicit.out.json").read_text())["model"]
assert preset == explicit
data = Path("datasets/water/tiny")
xyz = np.load(data / "set.000/coord.npy")[:1]
cell = np.load(data / "set.000/box.npy")[:1]
types = np.loadtxt(data / "type.raw", dtype=int)
with DeepPot("model.ckpt-2.pt") as a, DeepPot("dpa4c_explicit/model.ckpt-2.pt") as b:
    left, right = a.eval(xyz, cell, types), b.eval(xyz, cell, types)
for ref, got in zip(left, right, strict=True):
    print(ref.shape, np.max(np.abs(ref - got)))
    np.testing.assert_allclose(ref, got, rtol=0, atol=1e-5, equal_nan=False)
PY
```

For this check keep the data, layer seeds, training seed, precision and
CPU thread settings identical. If results differ, compare these settings
and both learning curves before attributing a difference to the model.
For a deployment comparison, use the same checkpoint on both paths.

## Tune the descriptor

| Key                      | Choice                                                                                                                                                                                                                                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rcut`                   | Positive radius in Å, 6.0 by default, or a non-increasing list with one entry per block. For `[6.0, 5.0]` the first block uses all neighbors within 6 Å and the second exchanges features along bonds within 5 Å. DPA4C has no `sel`.          |
| `n_blocks`               | Positive integer, default 1. Every additional block exchanges features again. Check close contacts before using a multi-block model outside the training range.                                                                                |
| `channels`, `lmax`       | Standard scalar widths are 8, 16, 32, 64 or 128. Maximum angular degree is 2, 3 or 4. Degree `l` has `2l+1` components per channel.                                                                                                            |
| `degree_channels`        | An explicit list of widths from degree zero upward overrides `channels` and `lmax`. Supply 3 to 5 positive integers, first at least 8 and divisible by 8, others at most the first. Keep the standard profile for native spin and compression. |
| `basis_type`, `n_radial` | `gaussian` and `bessel` train radial centers or frequencies. The suffix `/fix` keeps them fixed. The number of radial functions defaults to 16.                                                                                                |
| `radial_modes`           | At zero each ordered type pair rescales a shared radial profile. Positive integer values let each pair mix radial profiles. This differs from increasing the number of basis functions.                                                        |
| `density_floor`          | Positive values multiply the training mean of the cutoff-weighted neighborhood mass. This sets a lower scale for normalization in sparse neighborhoods. Zero keeps a fixed floor.                                                              |
| `use_amp`                | Defaults to false. For training on suitable GPUs this enables bfloat16 for the edge calculations. `training.enable_amp` can override it. See `dp skills read deepmd-train`.                                                                    |

The default full-neighborhood input needs no scan for a neighbor limit
or minimum distance. Training still samples environments for feature
calibration and computes the required model statistics. If neighborhood
masses are constant in that sample, check the units, cutoff and sampled
geometries. Include representative distances and coordination numbers.
Changing only the magnetic moments at fixed geometry can leave the
masses identical. Increase `model.data_stat_nbatch` if the current sample
misses available variation.

For strong compression of the structure or collision trajectories,
consider `model.bridging_method` before fitting. Multi-block models are
especially sensitive to very short contacts below roughly 45% of a
pair's covalent bond length. See
`dp skills read deepmd-model references/short-range.md`.

## Condition on frame charge and multiplicity

DPA4C presets leave frame conditioning off. To distinguish electronic
states at the same geometry, add these fields to `model.descriptor`
before training. Here the fallback is appropriate only if all missing
states really are neutral singlets.

```json
{
  "add_chg_spin_ebd": true,
  "default_chg_spin": [
    0,
    1
  ]
}
```

Use `null` for the default to require explicit states in an uncompressed
model. Supply `set.*/charge_spin.npy` of shape `(nframes, 2)`, with
total charge followed by spin multiplicity. For a reference state per
element, see `dp skills read deepmd-model references/reference-energies.md`.

To adapt the O₂ example from `dp skills read deepmd-data references/molecules.md`,
use `quickstart/dpa4c.json` and enable the embedding with a null default.
DPA4C needs variation in the calibration geometries. In the generator,
replace the line that assigns `xyz` with the following lines inside
the loop, before computing labels.

```python
if split == "train":
    r = np.array([1.20, 1.20, 1.22, 1.22])
xyz = np.zeros((len(states), 6))
xyz[:, 3] = r
```

Train and test as in that example. Compare the test energy and force
columns with explicit `DeepPot.eval` calls. Use the test split for the
fixed-geometry comparison since the training split has two bond lengths.
Inspect the differences at full precision. A small state response can
fall below the rounding of the training log.

## Plan for tabulation before training

Use a standard `float32` descriptor with `radial_modes` in 0, 2, 4 or
8 and no descriptor pair exclusions. Prefer an official preset for a
standard build. A custom combination may require additional compiled
shapes. A conditioned compressed model needs `default_chg_spin` for the
initial tables. Group predictions by state. To change states use a
`.pt2` with table rebuilding support, or an uncompressed model. On CPU,
use uncompressed export for a conditioned multi-block model.

Check the fitting network and shape requirements before training with
`dp skills read deepmd-freeze references/compression.md`. Preserve any
physically required inputs and choose uncompressed export if necessary.
