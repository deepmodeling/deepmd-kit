# Train on Cartesian Hessians

Run from `examples/`. Both inputs use DPA4C Nano and the same two
molecular systems. A frame with `N` atoms supplies a `(3N, 3N)` matrix of
second derivatives of energy with respect to Cartesian coordinates in
eV/Å². Each axis follows atom order, with x, y and z consecutive. Each
matrix occupies one flat row in `hessian.npy`.

## Supervise energy, force and curvature

The [single-task input](single.json) uses 15 atoms per training frame
and 18 per validation frame.

<!-- hessian-single -->

```bash
dp train training/hessian/single.json -o hessian-single.out.json
dp test -m hessian-single/model.ckpt-2.pt -s datasets/hessian/H10C5N2O -n 1 -d hessian-single/check
```

<!-- /hessian-single -->

Check for finite energy, force and Hessian errors. The 2,916 data rows
in `hessian-single/check.h.out` pair reference and predicted entries of a
54 × 54 Hessian in row-major order.

## Apply Hessian supervision to one task

The [multi-task input](multitask.json) trains separate fitting networks
on a shared descriptor. Both fit energies and forces. Only `H8C4N2O` uses
Hessian supervision. It sets the initial and final weights of the Hessian
loss, `start_pref_h` and `limit_pref_h`, to 1.

```bash
dp train training/hessian/multitask.json -o hessian-multitask.out.json
dp test -m hessian-multitask/model.ckpt-2.pt --task H8C4N2O -s datasets/hessian/H8C4N2O -n 1
dp test -m hessian-multitask/model.ckpt-2.pt --task H10C5N2O -s datasets/hessian/H10C5N2O -n 1
```

In `hessian-multitask.out`, check that each task has a finite training
error on its sampled step. The other task has `nan` in that row. Only
`H8C4N2O` has a Hessian training column. Both tasks can predict Hessians
from their fitted energies, so both tests can report Hessian errors on
these training frames.
