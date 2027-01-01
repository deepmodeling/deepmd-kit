# Train on Cartesian Hessians

Run from `examples/`. Both inputs use DPA4C Nano and the same two
molecular systems. A frame with `N` atoms supplies a `(3N, 3N)` matrix of
second derivatives of energy with respect to Cartesian coordinates in
eV/Å². Each axis follows atom order, with x, y and z consecutive. Each
matrix occupies one flat row in `hessian.npy`.

Use the [RHF data](../../datasets/hessian-rhf/) supplied with these
inputs. Each frame treats the molecule as an isolated neutral singlet.
The 100 Å cell separates periodic copies during training.

Each system uses one fixed atom order for all frames. The geometries
include unusually short carbon–carbon distances of about 1.02 Å in
frame 5 of `H10C5N2O` and frame 3 of `H8C4N2O` (counting from 0).
These frames contribute about 88% and 80% of the respective sums of
squared reference forces. Use these data to check derivative supervision.
Verify the atom identities and sampling before using them to assess
chemical accuracy.

## Supervise energy, force and curvature

The [single-task input](single.json) uses 15 atoms per training frame
and 18 per validation frame.

<!-- hessian-single -->

```bash
dp train training/hessian/single.json -o hessian-single.out.json &&
dp test -m hessian-single/model.ckpt-2.pt -s datasets/hessian-rhf/H10C5N2O -n 1 -d hessian-single/check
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
dp train training/hessian/multitask.json -o hessian-multitask.out.json &&
dp test -m hessian-multitask/model.ckpt-2.pt --task H8C4N2O -s datasets/hessian-rhf/H8C4N2O -n 1 &&
dp test -m hessian-multitask/model.ckpt-2.pt --task H10C5N2O -s datasets/hessian-rhf/H10C5N2O -n 1
```

In `hessian-multitask.out`, check that each task has a finite training
error on its sampled step. The other task has `nan` in that row. Only
`H8C4N2O` has a Hessian training column. Both tasks can predict Hessians
from their fitted energies, so both tests can report Hessian errors on
these training frames.

## Recalculate the reference labels

[recalculate.py](recalculate.py) reads the coordinates, cells and atom
types from `datasets/hessian-rhf/`. The [original labels](../../archive/hessian/)
fail a rotational consistency check and are kept separately. The script
computes energies, forces and Hessians together with restricted Hartree–Fock
and the STO-3G basis. It uses the negative Cartesian energy gradient
for forces and orders both Hessian axes by atom and Cartesian component.

Training uses the supplied arrays and needs no quantum chemistry software.
To reproduce them, run these commands from `examples/` in a separate
Python environment. Choose an unused directory for the result.

```bash
python -m pip install 'pyscf==2.15.1'
OMP_NUM_THREADS=1 python training/hessian/recalculate.py recomputed
```

Expect 11 frames in `recomputed/H8C4N2O` and 9 in `recomputed/H10C5N2O`.
