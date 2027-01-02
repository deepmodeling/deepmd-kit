# Fit water dipoles and polarizabilities

Run from `examples/`. With `type_map` set to `["O", "H"]`,
`atom_exclude_types = [1]` sets hydrogen contributions to zero. Hydrogen
atoms still enter the local environments. Keep all 192 sites in the
atomic labels in coordinate order. With `-a`, `dp test` compares only
the 64 oxygen sites. Frame labels describe the sum over sites.

The `mixed:4` batches draw four frames from systems with atomic or frame
labels. The loss uses the available labels in each frame. If all four
frames lack one kind of label, its error can appear as `nan`.
These systems reuse some geometries across tasks. Check each task's
boundary conditions separately. The label units and origin convention
are undocumented, so use these examples to verify the workflow.

## Dipoles

The [dipole input](dipole.json) uses three Cartesian components per
site. The `nopbc` file marks each dipole system as nonperiodic, so the
reader ignores the bundled `box.npy` files.

```bash
dp train properties/tensors/dipole.json -o dipole.out.json &&
dp test -m dipole/model.ckpt-2.pt -s datasets/water/dipole/validation/atomic -a -d dipole/sites &&
dp test -m dipole/model.ckpt-2.pt -s datasets/water/dipole/validation/global -d dipole/frame
```

## Polarizabilities

The [polarizability input](polar.json) uses periodic cells and nine
entries per site in row-major order. The predicted tensors are symmetric
even with `fit_diag` set to `false`. In the first validation frame, the
reference total has xy and yx components of 0.527 and 0.443. The reported
errors include this antisymmetric part of the reference.

```bash
dp train properties/tensors/polar.json -o polar.out.json &&
dp test -m polar/model.ckpt-2.pt -s datasets/water/polar/validation/atomic -a -d polar/sites &&
dp test -m polar/model.ckpt-2.pt -s datasets/water/polar/validation/global -d polar/frame
```

In `dipole/`, compare the 64 oxygen tensors per frame in
`sites.dipole.out` and one total tensor per frame in `frame.dipole.out`.
For `polar/` use `sites.polar.out` and `frame.polar.out`. Select rows
with `compared=1` to exclude the hydrogen slots. The site
tests cover 80 dipole frames and 60 polarizability frames. Both total
tensor tests cover 80 frames. Each test should report a finite RMSE.
