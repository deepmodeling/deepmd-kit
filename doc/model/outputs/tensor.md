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

The names `atom_dipole.npy` and `atom_polarizability.npy` take precedence
over their `atomic_` equivalents in each set. Training, validation and
`dp test` use the same order. In LMDB use a single key for each label.

In each `set.*` directory store one tensor per frame or one per atom in
coordinate order. Use `x y z` for a vector and row-major order
`xx xy xz yx yy yz zx zy zz` for a matrix, including both triangles.

Use `model.atom_exclude_types` to set contributions of selected types to
zero. For water with `type_map` set to `["O", "H"]`, `[1]` assigns a tensor
to each oxygen site. Hydrogens still enter the local environment. Keep
the full atom axis in the atomic label file and use zeros at hydrogen sites.

For `dp test -a` on compact labels, use `--train-data` or `--valid-data`
with the original data task. The reader assigns rows to that task's
selected elements in coordinate order. Only observed sites valid for
the model enter the error. Without a selection, supply all real atoms
or the full slot array.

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
one value per atom in `atom_weight.npy` or `atomic_weight.npy`. The
first file takes precedence. The weight multiplies the
residual **before squaring**. Missing weights default to one. Supply
finite values for all components of a labeled tensor, even at zero weight.

## Check the water examples

Run the dipole example from a fresh copy of `examples/` in the source tree.

Run the [dipole fit and the two tests](/examples/properties/tensors/README.md#dipoles).

The `-a` test compares all 64 oxygen sites on each of 80 frames in
`dipole/sites.dipole.out`. Check the total vector against its prediction for
each of the 80 frames in `dipole/frame.dipole.out`.

For polarizability, replace `dipole` with `polar` in each command,
including the data and output paths. Expect 60 site-labeled frames, 80 total-labeled frames and nine components per tensor.
The symmetric model cannot fit an antisymmetric part of the reference
tensor. Compare opposite off-diagonal entries in your labels.

For [Python inference](/skills/deepmd-predict/references/model-artifacts.md#prepare-your-own-frames),
use `infer.open_session` and request `dipole` or `polar` for site
predictions, `global_dipole` or `global_polar` for frame totals.
Select valid sites with `result.valid(name)` and match them to the
original slot indices. The polarizability keeps both matrix axes.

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
