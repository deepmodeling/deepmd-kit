# Train water models for different interactions

Work in a fresh copy of `examples/` from the source tree. The
[quickstart](../../quickstart/README.md) covers training, restart and export.
The inputs below illustrate how to change the physical model. These short
runs check the inputs and predictions. Validate the potential independently
before using it for simulations.

## Choose a training input

For example, fit a DPA4C model with periodic long-range electrostatics.

```sh
dp train training/water/long_range.json -o long_range.out.json &&
dp test -m long_range/model.ckpt-2.pt -s datasets/water/validation
```

Check that `long_range.out` reaches step 2 and the test reports finite energy
and force errors. Inspect the resolved model in `long_range.out.json`.
For another input, replace `long_range` throughout the commands with the
corresponding input name.

| Input                         | What the model computes                                                                                                            |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| [long_range](long_range.json) | DPA4C with periodic latent Ewald summation and zero total charge.                                                                  |
| [reference](reference.json)   | DPA4C with fixed isolated-atom energies from [e0.json](e0.json).                                                                   |
| [bridging](bridging.json)     | DPA4C with analytical ZBL repulsion and a smooth lower bound on the distances used by the descriptor.                              |
| [hybrid](hybrid.json)         | A single fitting network using both 4 Å SE-A and 6 Å SE-R features.                                                                |
| [linear](linear.json)         | A sum of two learned energies with different cutoffs.                                                                              |
| [pairtab](pairtab.json)       | A learned energy plus a fixed dispersion table.                                                                                    |
| [zbl](zbl.json)               | A transition from a repulsive pair table to a learned potential as the soft minimum neighbor distance increases from 0.5 to 0.8 Å. |

Most inputs use the two frames of `datasets/water/tiny`. The bridging
example draws two single-frame batches from the 80 frames in
`datasets/water/train/0` on one process. For each element pair, the
threshold can decrease only when the per-frame minima below the covalent
bond length occupy three distinct 10⁻⁶ Å intervals. This run therefore
keeps the initial thresholds.

In the `zbl` example, the training data do not exercise the switch.
Train with `DP_INTERFACE_PREC=high` and keep it set for the following
double-precision check of the same `zbl/model.ckpt-2.pt` weights.
An isolated O–H pair at 0.65 Å is in the switching region. At 0.4 Å
the force comes entirely from the table. The derivative includes the
change in table weight across the switch.

```python
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

with infer.open_session("zbl/model.ckpt-2.pt", device="cpu") as session:
    for distance in (0.4, 0.65):
        for step in (1e-5, 5e-6):
            positions = np.zeros((3, 2, 3))
            positions[:, 1, 0] = [distance - step, distance, distance + step]
            frames = AtomicFrames(positions, [0, 1], type_map=("O", "H"))
            values = session.predict(frames, outputs=("energy", "force"))
            energy = values["energy"]
            slope = (energy[2] - energy[0]) / (2 * step)
            np.testing.assert_allclose(
                values["force"][1, 1, 0], -slope, rtol=1e-6, atol=1e-6
            )
```

The isolated-atom energies in `e0.json` are illustrative values in eV.
For a physical fit, calculate them with the same reference method and
energy convention as the training data.

The [repulsion](H2O_tab_potential.txt) and [dispersion](dftd3.txt)
tables give distance in Å followed by O–O, O–H and H–H energies in eV.
These tables illustrate the input format. The D3 table spans 0.1 to
10 Å in 0.1 Å steps. Its last step to zero produces a sharp change
in force near the cutoff. The file does not identify the reference
functional. Use independently validated pair energies for simulation.
You can generate D3 data with
[simple-dftd3](https://github.com/dftd3/simple-dftd3). Check how the
reference labels were generated. If they exclude D3, train on those labels
without the table and add D3 once in LAMMPS, for example with the
[dispersion/d3 pair style](https://docs.lammps.org/pair_dispersion_d3.html).

## Merge experts for one task

The [DPA4.5 mixture of experts](../multitask/experts.json) shares a descriptor
and a fitting network across two tasks. Both networks use experts.
The first task trains on `datasets/water/train/0` and `train/1`, and
the second on `train/2`. Evaluate both on the same 80 validation frames.

```sh
dp train training/multitask/experts.json -o experts.out.json &&
dp test -m experts/model.ckpt-4.pt --task water_1 -s datasets/water/validation &&
dp test -m experts/model.ckpt-4.pt --task water_2 -s datasets/water/validation
```

Each of the four updates samples one task. In `experts.out`, the sampled
task should have finite errors. The other task has no measurements for
that step.

Merge `water_1` at its default charge and spin multiplicity. The option
`--elements all` retains separate weights for O and H. Keep the complete
`experts/model.ckpt-4.pt` checkpoint to resume training.

```sh
dp moe-merge experts/model.ckpt-4.pt --task water_1 --elements all -o experts/water_1.pt &&
dp test -m experts/water_1.pt -s datasets/water/validation
```

Compare the errors with those for `water_1` before merging. They should
agree within numerical precision. The merged checkpoint has one task.
