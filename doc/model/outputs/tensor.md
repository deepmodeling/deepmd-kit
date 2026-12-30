# Fit dipoles and polarizabilities

Use `dipole` for a vector that rotates with the system and `polar` for
a symmetric polarizability matrix. The sum of the atomic contributions
gives the frame tensor. Dipole trajectories can be used to compute
infrared spectra {cite:p}`Zhang_PhysRevB_2020_v102_p41121` and
polarizability trajectories to compute Raman spectra
{cite:p}`Sommers_PhysChemChemPhys_2020_v22_p10592`.

## Choose sites and labels

Select a descriptor with rotationally covariant features, such as
[SE-A](../representations/se-e2-a.md). Set `model.fitting_net.type` to the desired
quantity. Use the same units and origin convention throughout the data.
The model returns values in the units of the labels.

| Fitting type | Frame file           | Atomic file                 | Components per tensor |
| ------------ | -------------------- | --------------------------- | --------------------- |
| `dipole`     | `dipole.npy`         | `atomic_dipole.npy`         | 3                     |
| `polar`      | `polarizability.npy` | `atomic_polarizability.npy` | 9                     |

In each `set.*` directory store one tensor per frame or one per atom in
coordinate order. Use `x y z` for a vector and row-major order
`xx xy xz yx yy yz zx zy zz` for a matrix, including both triangles.

Use `model.atom_exclude_types` to set contributions of selected types to
zero. For water with `type_map` set to `["O", "H"]`, `[1]` assigns a tensor
to each oxygen site. Hydrogens still enter the local environment. Keep
the full atom axis in the atomic label file and use zeros at hydrogen sites.

## Fit frame and atomic labels together

Set `loss.type` to `tensor`. Supply both `pref` for the frame term and
`pref_atomic` for the atomic term. Choose nonnegative values with at least
one positive weight. The loss adds the two weighted mean squared component
errors. The frame term compares total tensors. The atomic term compares
only included sites. In the training log, `rmse_global_*` divides each
frame residual by its number of included sites before computing the RMSE.
For the water examples, the divisor is 64.

Systems with frame labels and systems with atomic labels can share a
training run. An absent label contributes no error. A diagnostic for a
batch with no corresponding labels can therefore be `nan`. To weight
individual sites, set `loss.enable_atomic_weight` to `true` and supply
one value per atom in `atomic_weight.npy`. The weight multiplies the
residual **before squaring**. Missing weights default to one. Supply
finite values for all components of a labeled tensor, even at zero weight.

## Check the water examples

Run the dipole example from a fresh copy of `examples/` in the source tree.

```{include} ../../../examples/properties/tensors/README.md
---
start-after: <!-- dipole -->
end-before: <!-- /dipole -->
---
```

The `-a` test compares the selected sites. Each row of `dipole/sites.out`
contains the reference components for all 64 oxygen sites followed by
the predicted components. The frame test writes a single reference vector
followed by its prediction in `dipole/frame.out`.

For polarizability, replace `dipole` with `polar` in each command,
including the data and output paths. Expect nine components per tensor.
The symmetric model cannot fit an antisymmetric part of the reference
tensor. Compare opposite off-diagonal entries in your labels.

In Python, open either checkpoint with {py:class}`~deepmd.infer.DeepTensor`.
Pass the [coordinates, cell and type indices](../../inference/python.md#prepare-your-own-frames)
to `model.eval(coord, cell, atype)`. By default it returns a tensor for
every input atom, with zeros at excluded sites. To compare with the
prediction columns of `dipole/sites.out`, select the oxygen rows and
flatten them in input order. Set `atomic=False` for frame totals.

For deployment [freeze the model](../../freeze/freeze.md) to `.pt2` and see
[the native interface](../../inference/cxx.md) or the
[LAMMPS commands](../../third-party/lammps-command.md).

## How the tensors rotate

For atom $i$, let $R_i$ contain $M$ rows of Cartesian vectors that rotate
with its environment. For SE-A let $U_i$ contain the three directional
columns of the environment matrix. Then $R_i=(\mathcal G^i)^{\mathsf T}U_i/N_c$
with embedding matrix $\mathcal G^i$ and neighbor capacity $N_c$. The fitting network
maps the invariant descriptor to a vector of coefficients $a_i$ or a
symmetric coefficient matrix $P_i$. Before type scaling and any isotropic
diagonal shift, the two constructions are

```math
\boldsymbol\mu_i = R_i^{\mathsf T} a_i,\qquad
\boldsymbol\alpha_i = R_i^{\mathsf T} P_i R_i.
```

With `fit_diag` enabled, $P_i$ is diagonal in the $M$ feature channels.
The resulting Cartesian matrix can still contain off-diagonal entries.
With `fit_diag` disabled, the fitting network supplies a full matrix that
is symmetrized before contraction. Rotating the system by $Q$ sends the
frame dipole to $Q\boldsymbol\mu$ and the frame polarizability to
$Q\boldsymbol\alpha Q^{\mathsf T}$.

The tensor construction is adapted from Zeng et al.
{cite:p}`Zeng_JChemPhys_2023_v159_p054801` under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
