# Fit water dipoles and polarizabilities

Run from `examples/`. Both models assign a contribution to each of
64 oxygen atoms. Hydrogen atoms enter the local environments and have
zero tensor contributions. The atomic labels retain all 192 atoms in
coordinate order. Frame labels describe the sum over sites.

The `mixed:4` batches draw four frames from systems with atomic or frame
labels. The loss uses the available labels in each frame.

## Dipoles

The [dipole input](dipole.json) uses nonperiodic frames with three
Cartesian components per site.

```bash
dp train properties/tensors/dipole.json -o dipole.out.json
dp test -m dipole/model.ckpt-2.pt -s datasets/water/dipole/validation/atomic -n 1 -a -d dipole/sites
dp test -m dipole/model.ckpt-2.pt -s datasets/water/dipole/validation/global -n 1 -d dipole/frame
```

## Polarizabilities

The [polarizability input](polar.json) uses periodic cells with nine
entries per site, in row-major order.

```bash
dp train properties/tensors/polar.json -o polar.out.json
dp test -m polar/model.ckpt-2.pt -s datasets/water/polar/validation/atomic -n 1 -a -d polar/sites
dp test -m polar/model.ckpt-2.pt -s datasets/water/polar/validation/global -n 1 -d polar/frame
```

In `dipole/` or `polar/`, check that the data row in `sites.out` contains
64 reference tensors followed by 64 predictions. The row in `frame.out`
contains one reference tensor and one prediction. Each test should report
a finite RMSE.
