# Fit long-range interactions with latent charges

Use `model.long_range` with a DPA4, DPA4.5 or DPA4C scalar energy
model. A charge network reads each atom's local features. Its learned
charges interact beyond the descriptor cutoff. Train against the total
energy in eV, forces in eV/Å and, when available, virial in eV.
The usual `ener` loss applies. No atomic charge labels are required.

## Run periodic water

Start in a fresh directory. This example adds latent Ewald summation
(LES) to DPA4C Nano. The cell in each water frame selects periodic
boundary conditions. The constraint makes the single charge channel
neutral in every frame.

```sh
dp skills example water &&
cd water &&
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
cfg["model"]["long_range"] = {
    "type": "latent_charge",
    "periodic": True,
    "kernel": {"type": "les", "alpha": 1.0},
    "charge_constraint": {"source": "neutral"},
}
cfg["training"]["enable_compile"] = False
Path("periodic.json").write_text(json.dumps(cfg, indent=2))
PY
dp train periodic.json &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny
```

Expect two steps in `lcurve.out` and finite energy and force errors.
This tests the input and execution on both training frames. For a comparison
with a sum of Gaussians (SOG), run the example in another fresh directory
with the entire `kernel` value replaced by `{"type": "sog"}`. Remove
`alpha` because it belongs to LES.

Inspect the settings saved in the checkpoint, then translate one atom by
the first lattice vector. This leaves the physical periodic configuration
unchanged.

```sh
python - <<'PY'
from pathlib import Path

import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

system = Path("datasets/water/tiny")
data = system / "set.000"
x = np.load(data / "coord.npy")[:1].reshape(1, -1, 3)
box = np.load(data / "box.npy")[:1].reshape(1, 3, 3)
types = np.loadtxt(system / "type.raw", dtype=int)
names = ("energy", "force", "virial")
with infer.open_session("model.ckpt-2.pt") as session:
    assert session.type_map == ("O", "H")
    frame = AtomicFrames(x, types, pbc=True, cell=box)
    result = session.predict(frame, outputs=names)
    shifted = x.copy()
    shifted[0, 0] += box[0, 0]
    image = AtomicFrames(shifted, types, pbc=True, cell=box)
    check = session.predict(image, outputs=names)
    for name in names:
        assert np.isfinite(result[name]).all() and np.isfinite(check[name]).all()
        print(name, result[name].shape, np.abs(result[name] - check[name]).max())
PY
```

The three shapes are `(1,)`, `(1, 192, 3)` and `(1, 3, 3)`. The final
column gives the largest absolute differences in energy, force and
virial, respectively. Expect small differences at the evaluation
precision. Large changes warrant checking the cell vectors, coordinate
units and periodic input. The model definition records initial settings.
Trainable kernel parameters may differ after fitting.

## Choose a kernel and charge model

For an isolated system the long-range term adds
`14.3996 × sum(q_i,c q_j,c K(r_ij))` in eV, summed over distinct pairs
`i < j` and charge channels `c`. Charges are in elementary charges,
distances in Å and the kernel in Å⁻¹. Each atom receives half of each
pair energy. Forces and virials include the response of the charges
to changes of geometry. Treat the charges as learned variables.
Total energy labels alone cannot identify a unique atomic charge partition.

| `model.long_range.kernel.type` | Distance dependence and inputs                                                                                                                                                                               |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `les` (default)                | `erf(alpha × r) / r` approaches `1/r` at large separation. Positive `alpha` defaults to 1 Å⁻¹.                                                                                                               |
| `sog`                          | `sum(a × exp(-r² / (2σ²)))` can represent a finite-range approximation to `1/r`. Provide positive `width` values σ in Å and one shared `amplitude` or one per width in Å⁻¹. Amplitudes may have either sign. |

Omit both SOG lists to start with 12 Gaussian widths in a geometric
sequence. Set `n_gaussian`, `base_width` in Å and `width_ratio` greater
than one to choose that sequence. For example, a fixed two-term kernel
is `{"type":"sog","width":[1.5,3.0],"amplitude":[0.4,0.2],"trainable":false}`.
Kernel parameters train by default. `kernel.trainable` and
`charge_net.trainable` control different parameters.

Set `channels` to the number of independent charges per atom (default 1).
All channels use the same kernel. The charge network has hidden widths
`charge_net.neuron: [64, 64]` by default. It uses the energy fitting's
frame and atomic inputs and inherits its activation, `resnet_dt` and
precision unless overridden.

### Specify a total charge only when justified

Omitting `charge_constraint` leaves **all** channels unconstrained.
An empty constraint object selects neutrality. A supplied constraint
shifts every real atom in one zero-based `channel` (default 0) by
`(Q - sum(q)) / N` for `N` real atoms and prescribed total charge `Q`.
Other channels remain free.

| `charge_constraint.source` | How to supply `Q` in elementary charges                                                                                                                                                                                                         |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `neutral`                  | Use zero for every frame.                                                                                                                                                                                                                       |
| `charge_spin`              | Enable `model.descriptor.add_chg_spin_ebd` and provide `set.*/charge_spin.npy` of shape `(frames, 2)`. Its columns are charge and spin multiplicity. Pass the same pair as `charge_spin=` to Python prediction. Only the first column sets `Q`. |
| `fparam`                   | Set `model.fitting_net.numb_fparam` to the number of frame parameters. Put `Q` in the zero-based column `fparam_index` (default 0) of `set.*/fparam.npy`. Pass these same parameters as `fparam=` at prediction.                                |

Embedding a frame charge in the descriptor alone does not constrain
the total latent charge. A default electronic state can hide a missing
file. For charged systems verify each frame against the original records.

```sh
dp skills read deepmd-data references/molecules.md
```

## Match the boundary conditions

For an isolated system put an empty `nopbc` beside `type.raw`, omit
`box.npy` and pass `cells=None` to Python. The direct sum visits all
pairs and has quadratic cost. `periodic` defaults to `false` and rejects
cells. With `periodic: true`, frames without a cell still use the direct
sum. Keep different boundary conditions in separate batches.

Check the direct sum with two identical isolated atoms. Use one LES
channel with `kernel.trainable` false, `descriptor.add_chg_spin_ebd` true
and `charge_constraint.source` set to `charge_spin`. Set the total
charge to +2 and keep the multiplicity fixed. Use two separations
`r1` and `r2` in Å beyond the local cutoff with no pair exclusions
or other atomic inputs. Symmetry and the constraint give each atom
charge +1. The local energies cancel, so `E(r2) - E(r1)` should equal
`14.3996 × [K(r2) - K(r1)]` in eV. Periodic translation alone cannot
check this contribution.

For periodic data supply a nonsingular `set.*/box.npy` of shape
`(frames, 9)` with the three lattice vectors as rows in Å. The
reciprocal sum removes the free-space self interaction and omits the
zero mode. A uniform background then compensates a net charge. This
convention leaves the predicted charge sum unchanged.

Set `k_grid_mode` inside `model.long_range` for periodic training.

| Mode            | Choice and checks                                                                                                                                                                                                                               |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pme` (default) | Smooth particle-mesh Ewald. `pme_order` is the B-spline order, at least 2, default 8. Positive `pme_spacing` sets maximum mesh spacing in Å. Decrease it to check convergence.                                                                  |
| `ragged`        | Sum the reciprocal vectors within the cutoff for each cell separately. Use as a direct check of the mesh on small systems.                                                                                                                      |
| `fixed`         | Use one integer grid for the batch. Statistics determine its bounds unless `k_grid_bounds` gives three nonnegative integers, at least one positive. A truncation warning means a cell needs a larger grid. Increase its bounds or use `ragged`. |

`kspace_tolerance` lies strictly between 0 and 1 (default `1e-8`).
It sets the relative weight at the wave-number cutoff `k_max`. The
default mesh spacing is `0.75 π / k_max`. Set `decouple_k_grid: true`
to keep the initial cutoff as the kernel trains. Check convergence on
your largest and most skewed cells as well as at typical dimensions.
Each periodic frame uses its own global cell to choose the PME mesh.
Compare a frame alone and in a batch with a larger cell. At fixed
precision and weights the energies, forces and virials should agree
within numerical precision. Test mesh convergence separately by
decreasing `pme_spacing` and comparing with the `ragged` sum.

For a fixed grid, `dp change-bias --mode set` sizes missing bounds
from the sampled cells and saves them for the selected task. It keeps
existing bounds, even if the new cells require a larger grid. Reload
the checkpoint and check forces and energies across the range of cells.

## Check combinations and deployment

- Atomic spin models, property heads, tabulated ZBL switching and
  `atom_exclude_types` are incompatible with this long-range term. Use
  zone bridging for short-range repulsion. `descriptor.exclude_types`
  removes local interactions while retaining long-range pairs. Model
  `pair_exclude_types` affects both contributions and requires
  `periodic: false`.
- For `linear_ener` put `long_range` on a learned submodel and pair
  exclusions on the composition. A periodic long-range term must be
  the only long-range term in the combination.
- For the supported PyTorch builds, see
  `dp skills read deepmd-install references/packages.md`. To train
  without compilation, set `training.enable_compile` to `false`.
- `dp freeze` preserves the source summation method. To convert an
  explicit periodic sum to PME, specify `--periodic pme`. Compare the
  reloaded energy, forces and virial with the same checkpoint on the
  same cells. Test descriptor compression separately.
- In LAMMPS use `pair_style deepmd` with a `.pt2` model, enable
  `atom_modify map yes` before reading the system, and select three
  periodic axes or none. A separate electrostatic solver for these
  charges would double count the interaction. For model deviation with
  a long-range term, include it in every model for nonperiodic `deepmd`
  runs and all `deepmd/kk` runs.

For a single-rank run check that the program accepts external
candidates on the chosen device. For multiple ranks, check the
declared domain exchanges, including the long-range sum. Compare the
same frame against a single-rank result before integrating.

```sh
dp skills read deepmd-model references/short-range.md
dp skills read deepmd-freeze references/compression.md
dp skills read deepmd-freeze references/gpu.md
dp skills read deepmd-lammps
```

To assess the benefit of a long-range term, compare with an otherwise
matched local fit. Hold out separations beyond the local cutoff or
cell sizes absent from training. Evaluate all terms in the same units
and check sensitivity to mesh resolution before interpreting differences.
