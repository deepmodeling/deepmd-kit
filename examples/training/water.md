# Train water models for different interactions

Work in a fresh copy of `examples/` from the source tree. The
[quickstart](../quickstart/README.md) covers training, restart and export.
The inputs below illustrate how to change the physical model. These short
runs check the inputs and predictions. Validate the potential independently
before using it for simulations.

## Choose a training input

For example, fit a DPA4C model with periodic long-range electrostatics.

```sh
dp train training/long_range/input.json -o long_range.out.json
dp test -m long_range/model.ckpt-2.pt -s datasets/water/validation -n 1
```

Check that `long_range.out` reaches step 2 and the test reports finite energy
and force errors. Inspect the resolved model in `long_range.out.json`.
For another input, replace `long_range` throughout the commands with the
corresponding directory name.

| Directory                           | What the model computes                                                                                                            |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| [long_range](long_range/input.json) | DPA4C with periodic latent Ewald summation and zero total charge.                                                                  |
| [reference](reference/input.json)   | DPA4C with fixed isolated-atom energies from [e0.json](reference/e0.json).                                                         |
| [bridging](bridging/input.json)     | DPA4C with short-range ZBL repulsion and contact distances estimated for each element pair.                                        |
| [hybrid](hybrid/input.json)         | A single fitting network using both 4 Å SE-A and 6 Å SE-R features.                                                                |
| [linear](linear/input.json)         | A sum of two learned energies with different cutoffs.                                                                              |
| [pairtab](pairtab/input.json)       | A learned energy plus a fixed dispersion table.                                                                                    |
| [zbl](zbl/input.json)               | A transition from a repulsive pair table to a learned potential as the soft minimum neighbor distance increases from 0.5 to 0.8 Å. |

Most inputs use the two frames of `datasets/water/tiny`. The bridging
example uses all 80 frames of `datasets/water/train/0` to estimate
short-distance limits. Neither a typical water configuration nor the
training error establishes accuracy at close contact.

The isolated-atom energies in `e0.json` are illustrative values in eV.
For a physical fit, calculate them with the same reference method and
energy convention as the training data.

The [repulsion](zbl/H2O_tab_potential.txt) and [dispersion](pairtab/dftd3.txt)
tables give distance in Å followed by O–O, O–H and H–H energies in eV.
The example D3 table uses a coarse 0.1 Å grid. A source for generating D3
data is [simple-dftd3](https://github.com/dftd3/simple-dftd3). The water
labels omit dispersion, so fitting the sum to these labels makes the
network compensate for the table. For simulations with dispersion, train
on uncorrected labels and add the correction once at simulation time,
for example with the LAMMPS
[dispersion/d3 pair style](https://docs.lammps.org/pair_dispersion_d3.html).

## Merge experts for one task

The [DPA4.5 mixture of experts](experts/input.json) shares a descriptor
and a fitting network across two tasks. Both networks use experts.
The first task trains on `datasets/water/train/0` and `train/1`, and
the second on `train/2`. Evaluate both on the same validation frame.

```sh
dp train training/experts/input.json -o experts.out.json
dp test -m experts/model.ckpt-4.pt --task water_1 -s datasets/water/validation -n 1
dp test -m experts/model.ckpt-4.pt --task water_2 -s datasets/water/validation -n 1
```

Each of the four updates samples one task. In `experts.out`, the sampled
task should have finite errors. The other task has no measurements for
that step.

Merge the first task and keep its individual element weights.

```sh
dp moe-merge experts/model.ckpt-4.pt --task water_1 --elements all -o experts/water_1.pt
dp test -m experts/water_1.pt -s datasets/water/validation -n 1
```

Compare the errors with those for `water_1` before merging. They should
agree within numerical precision. The merged checkpoint has one task.
