# Fit and evaluate the energy Hessian

The Cartesian Hessian describes the local curvature of the energy. For
$N$ atoms, let $\mathbf x$ contain the $d=3N$ coordinates in atom order, with
$x$, $y$, $z$ consecutive within each atom. Each matrix element is

```math
H_{ab}=\frac{\partial^2 E}{\partial x_a\,\partial x_b}
      =-\frac{\partial F_a}{\partial x_b}.
```

Use an [energy model](energy.md) with differentiable forces.
A checkpoint can predict a Hessian without Hessian training. Supervise
curvature when you have reference matrices and want their errors to
contribute to training.

## Prepare full matrices

Provide the entire $d\times d$ matrix in eV/Å² in row-major order.
Use the same atom order as `coord` on **both** axes. A packed triangle or
a mass-weighted dynamical matrix has different semantics.

For full-matrix training, store `set.*/hessian.npy` with shape
`(nframes, d * d)` for unpadded NumPy or HDF5 frames. In a [mixed-type
system](../../data/system.md#mixed-type) with padding, allocate three rows
and columns per atom slot and fill the padded rows and columns with zeros.
The loss counts only real atoms when computing $d$.

Alternatively, store a flattened `hessian` field in each [LMDB frame](../../data/system.md#lmdb-datasets).
LMDB also accepts a matrix for the real atoms alone. For projected training,
use LMDB with the same full matrices. Supply a matrix for every training
and validation frame of the supervised task. Other tasks may use energy
and force labels alone.

## Train on all entries

In the `ener` loss set `start_pref_h` or `limit_pref_h` to a nonzero value
and omit `hvp`. The alias `ener_hess` accepts the same options. Both
weights zero disable the curvature term. Like the energy and force terms,
it follows the [loss weight schedule](energy.md#loss).

For `loss_func` set to `mse`, each frame contributes
$\|H-H^\ast\|_F^2/d^2$, the mean squared error over all matrix entries.
Here $H^\ast$ is the reference. With `mae` the loss averages absolute
errors instead. Padding contributes neither rows nor columns to this
average. Each frame has equal weight regardless of size. The full-matrix
term does not support Huber loss.

`dp test` pools individual Hessian entries across labeled frames.
A frame with twice as many real atoms therefore contributes four
times as many entries to the reported Hessian error. The training
loss gives those two frames equal weight.

Run this DPA4C Nano example from a fresh copy of the source `examples/`
directory. It uses energy, force and Hessian labels from the same
isolated-molecule RHF/STO-3G calculations. See `training/hessian/README.md`
for the calculation settings and reproduction steps.

```{include} ../../../examples/training/hessian/README.md
---
start-after: <!-- hessian-single -->
end-before: <!-- /hessian-single -->
---
```

Look for `rmse_h` in `hessian-single.out`. The test frame has 18 atoms.
Expect $54^2=2916$ data rows in `hessian-single/check.h.out`. Each row
contains a reference entry and its prediction. To share a descriptor with a task trained on
energy and forces alone, see `training/hessian/multitask.json`.

## Hessian-vector products

Choose a Hessian-vector product (HVP) to compare curvature along sampled
directions without assembling the predicted matrix. Use a nonmagnetic,
differentiable energy model with all atom types included. Only frame
virials are supported alongside this objective.

Keep the nonzero Hessian weight and set `loss.hvp` to an object. An
empty object selects exact differentiation with one probe. The following
value of `loss.hvp` uses two probes.

```json
{
  "method": "exact",
  "num_probes": 2
}
```

For each frame, `num_probes` gives a positive number $K$ of independent
vectors $z_k$ with entries $+1$ or $-1$ of equal probability. Training
redraws them on each visit. Validation fixes them per frame. The projected
loss for that frame is

```math
L_{\rm HVP}=\frac{1}{K d^2}
\sum_{k=1}^K\left\|H z_k-H^\ast z_k\right\|_2^2.
```

For exact products its expectation equals the full-matrix MSE, since
$\mathbb E[zz^{\mathsf T}]=I$. The projected term always uses squared
errors, including when the other targets use MAE or Huber loss. The
`rmse_hvp` diagnostic takes the square root after averaging over frames.
With Hessian labels and a compatible checkpoint, `dp test` compares the
full matrix even after HVP training.

For centered differences of forces, use the following value instead.

```json
{
  "method": "finite_difference",
  "num_probes": 2,
  "displacement": 0.001
}
```

The positive displacement $h$ is in Å per Cartesian component. The
approximation is $Hz\approx[F(\mathbf x-hz)-F(\mathbf x+hz)]/(2h)$. A large step can
introduce truncation error and a very small one can amplify roundoff.
Check sensitivity to $h$ on representative frames. Omit `displacement`
for exact products.

Both displaced forces must come from the same energy function. Set
`moe.mat_prob` to zero for element-specific experts. For Uni-Mol, set
`dropout`, `emb_dropout`, `attention_dropout` and `activation_dropout`
to zero. Both methods evaluate other supervised quantities at the
undisplaced coordinates.

## Request a matrix in Python

Run this in the same `examples/` directory after training.

```python
from pathlib import Path

import numpy as np

from deepmd.infer import DeepPot

system = Path("datasets/hessian-rhf/H10C5N2O")
data = system / "set.000"
types = np.loadtxt(system / "type.raw", dtype=int)
coord = np.load(data / "coord.npy")[:1]
cell = np.load(data / "box.npy")[:1]
with DeepPot("hessian-single/model.ckpt-2.pt") as model:
    energy, force, virial, hessian = model.eval(coord, cell, types, hessian=True)
print(hessian.shape)
```

The final array has shape `(nframes, 3 * natoms, 3 * natoms)`, here
`(1, 54, 54)`. With `atomic=True` the Hessian still comes last. Padded
rows and columns are zero. On-demand matrices require a differentiable
training checkpoint. Frozen `.pt2` and `.pte` models cannot add this
output at evaluation time.
