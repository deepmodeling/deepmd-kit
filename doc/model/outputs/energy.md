# Fit energies, forces and virials

An energy model predicts the potential energy of a configuration. Its
coordinate and strain derivatives give forces and the virial, so all
three observables constrain the same energy surface.

The [water training example](../../train/training.md) fits energies and
forces for 192 atoms per frame. Its [test files](/skills/deepmd-predict/references/held-out-evaluation.md#read-the-detail-files)
show both total and per-atom energies. The dataset has no virial labels.

## Choose the labels

Add the available labels to each `set.*` directory in the
[training system](../../data/system.md). For a frame with $N$ atoms, use
the following units and ordering.

| File            | Values per frame                                      | Unit | Weight suffix |
| --------------- | ----------------------------------------------------- | ---- | ------------- |
| `energy.npy`    | One total energy                                      | eV   | `e`           |
| `force.npy`     | $3N$ components, `x y z` per atom in coordinate order | eV/Å | `f`           |
| `virial.npy`    | Nine components, `xx xy xz yx yy yz zx zy zz`         | eV   | `v`           |
| `atom_ener.npy` | $N$ atomic energy labels in coordinate order          | eV   | `ae`          |

The energy and virial files hold frame totals even when the loss compares
per-atom errors. Convert stress to the [virial convention](#forces-and-virials)
below using the reference calculation's sign and volume conventions. Omit
unavailable labels. A stored zero is a measurement and contributes to the loss.

For magnetic configurations, supply the moments and use the
[spin loss](spin.md). With reference second derivatives,
add [Hessian supervision](hessian.md) to the energy loss.

## The fitting network

For the standard `ener` fitting network, the descriptor $D_i$ describes the
environment of atom $i$. The network maps it to an atomic contribution $E_i$.
A local model sums these contributions,

```math
E_i=\mathcal F(D_i,P_i,Q),\qquad E=\sum_i E_i.
```

The optional vector $P_i$ contains `numb_aparam` parameters per atom from
`aparam.npy`. The optional vector $Q$ contains `numb_fparam` parameters per
frame from `fparam.npy`, for example an electronic temperature. Supply
the same conditions and units at prediction time. Total energies alone
do not uniquely determine an atomic energy partition.

Use `model.fitting_net.neuron` to choose hidden layer widths. Equal
successive hidden widths support a residual connection. With `resnet_dt`
enabled a learned scale multiplies the residual branch. The fitting
`seed` controls parameter initialization. See the
[training input reference](../../train/train-input.rst) for model-specific
options.

## Forces and virials

For a periodic cell with lattice vectors stored as the rows of $h$, the
force and virial conventions are

```math
F_{i\alpha}=-\frac{\partial E}{\partial r_{i\alpha}},\qquad
\Xi_{\alpha\beta}=-\sum_\gamma
\left.\frac{\partial E}{\partial h_{\gamma\alpha}}\right|_{\rm fractional}
h_{\gamma\beta}.
```

The cell derivative keeps fractional positions fixed. Use the total
energy, including any [long-range terms](../interactions/long-range.md),
for finite-difference checks.

## Loss

Set `loss.type` to `ener`. For each term $j$ choose `start_pref_*` and
`limit_pref_*` using the suffixes above. For example, set both `start_pref_v`
and `limit_pref_v` to zero to omit virial supervision. Equal nonzero weights
keep a term constant. With learning rate $\eta$ and configured starting
rate $\eta_0$, the total objective and the interpolated weights are

```math
L=\sum_j p_j L_j,\qquad
p_j=p_j^{\rm limit}+
\left(p_j^{\rm start}-p_j^{\rm limit}\right)\frac{\eta}{\eta_0}.
```

For `loss_func` set to `mse`, let $\Delta$ denote prediction minus
reference. For one frame with $N$ included atoms,

```math
L_e=\frac{(\Delta E)^2}{N^q},\quad
L_f=\frac{1}{3N}\sum_{i,\alpha}(\Delta F_{i\alpha})^2,\quad
L_v=\frac{1}{9N^q}\sum_{\alpha,\beta}(\Delta\Xi_{\alpha\beta})^2.
```

The `ae` term averages squared residuals against `atom_ener.npy` over
the included atoms, $L_{ae}=N^{-1}\sum_i (\Delta E_i)^2$.

For total energy and virial, the default is $q=1$. Set
`intensive_ener_virial` to `true` for $q=2$.
This squares the error **after** division by $N$. Two frames with the
same per-atom energy error then contribute equally, even if one has
twice as many atoms. The default gives that larger frame twice the
energy loss.

In batches with different atom counts, energy and virial terms average over
labeled frames. Atomic terms pool the included components across labeled
frames. Each term uses its own labels and count. The `rmse_e` and `rmse_v`
diagnostics always use per-atom residuals, independent of $q$. The
`rmse_f` diagnostic uses force components. Read individual columns in
`lcurve.out` to assess accuracy since the combined objective depends
on the chosen weights.

### Alternatives to squared errors

Set `loss_func` to `mae` for absolute errors.
Energy and virial errors are divided by $N$. In the learning curve, `e`,
`f`, `v`, `ae` and `pf` diagnostics use the `mae_` prefix. The `gf`, `h`
and `hvp` diagnostics retain `rmse_`. The combined `rmse` is the square
root of the weighted objective.

For a penalty that is quadratic near zero and linear beyond a threshold,
set `loss_func` to `huber`. The `huber_delta` option
accepts one threshold or three thresholds in energy, force, virial order,
including entries for disabled terms. Energy and virial thresholds apply
to per-atom residuals. Atomic energy uses the energy threshold.

Huber loss excludes `relative_f`, the `pf` and `gf` terms below and
full Hessian supervision. [Hessian-vector products](hessian.md#hessian-vector-products)
use their own squared error.

For MAE or Huber, set `f_use_norm` to `true` to apply the `f` penalty to
the Euclidean length of each atom's force error. The default treats components
separately. The `pf` term always uses components and `gf` uses squared
errors in projected forces.

### Relative and weighted forces

The ordinary `f` and weighted `pf` terms supervise only atoms selected
to contribute to the energy. An atom outside this selection can still
experience a force through its effect on other atoms.

For forces that span a wide range, set `relative_f` to a positive force
scale $\nu$ in eV/Å. The force residual becomes
$\Delta\mathbf F_i/(\|\mathbf F_i^\ast\|_2+\nu)$, where
$\mathbf F_i^\ast$ is the reference. The scale limits the weight of
near-zero forces. The `f` and `pf` diagnostics in the training log become
dimensionless. Use [`dp test`](/skills/deepmd-predict/references/held-out-evaluation.md) for force errors in eV/Å.

To emphasize selected atoms, set `start_pref_pf` and `limit_pref_pf`
and provide one nonnegative weight $w_i$ per atom in `atom_pref.npy`.
For MSE the additional term is
$L_{pf}=\sum_{i,\alpha}w_i(\Delta F_{i\alpha})^2/(3N)$.
A larger weight increases the penalty without changing the denominator.
Supply finite force labels even for atoms with zero weight.
Set `use_default_pf` to `true` for unit weights where the file is absent.
The ordinary `f` term remains active unless both its weights are zero.

For $K$ generalized coordinates, set `numb_generalized_coord` to $K$,
use the `gf` prefactors and provide the Jacobian `drdq.npy` with $3K$
values per atom, Cartesian axis first. The loss compares the projected
forces $J^{\mathsf T}F$ by MSE with
$J_{i\alpha,k}=\partial r_{i\alpha}/\partial q_k$. It uses unscaled
Cartesian residuals without atom weights. Each column of the Jacobian
requires valid forces and references on every real atom where the column
has a nonzero coefficient, including atoms excluded from the energy sum.
The loss skips a projection if any required contribution is missing.
Other columns can still contribute. Use the same number of atoms within each batch.

### Weighted sums of atomic energies

For a signed combination of atomic contributions, enable
`loss.enable_atom_ener_coeff` and put one coefficient $c_i$ per atom
in `atom_ener_coeff.npy`. The energy term compares $\sum_i c_iE_i$ to
`energy.npy` {cite:p}`Zeng_JChemTheoryComput_2023_v19_p1261`. An absent
coefficient file gives every atom coefficient one.

When training fits energy biases from frame labels, each element contributes
the sum of its coefficients in that frame. The same rule applies to
`training.change_bias_after_training`. If the coefficients for an
element sum to zero in a frame, that frame gives no information about the
element's bias.

[Full validation](../../train/monitoring.md#select-a-checkpoint-using-the-full-validation-set)
uses the weighted sum even when both energy loss weights are zero. Forces,
virials, [`dp test`](/skills/deepmd-predict/references/held-out-evaluation.md) and [`dp change-bias`](../../train/change-bias.md)
use the ordinary model energy.

### Symmetric virial labels

If the reference contains only symmetric virials, set `loss.symm_virial`
to `true`. The loss compares $(\Xi+\Xi^{\mathsf T})/2$ on both sides
and retains the nine-component mean. The default compares all components
directly. The setting leaves the model's full prediction unchanged.

Validation uses the same convention. Look for `rmse_symm_v` or
`mae_symm_v` in the learning curve and `SYMM_V` or `SYMM_S` in full
validation. Keep `validating.validation_metric` names such as `V:RMSE`
or `S:MAE`. Pass `--symm-virial` to `dp test` to apply the same comparison
to a separate evaluation. Changing this convention requires a fresh run
when full validation stores best-checkpoint scores.

## Isolated-atom energy reference

A fitted output bias supplies a constant per type. To prescribe the
energy of an isolated atom, set **both** `model.preset_out_bias.energy`
and `model.fitting_net.vacuum_ref`. The first sets the bias $b_t$ of
each type $t$. The second subtracts the network prediction for an
isolated atom of that type,

```math
E_i=b_t+\mathcal F(D_i,P_i,Q)
       -\mathcal F(D_t^{\rm isolated},P_i,Q).
```

Both evaluations use the same fitting weights, atomic parameters and frame
parameters. If the fitting network uses a [case embedding](../../train/multi-task-training.md#share-only-part-of-the-model)
to identify the task, both evaluations use the same embedding.
An isolated atom in its reference state then contributes exactly $b_t$
through this fitting network. With a preset alone the learned contribution
can still be nonzero. Omit `model.preset_out_bias.energy` to fit the bias
from training data and use the ordinary network output. Do not
combine `vacuum_ref` with the fitting option `atom_ener`.

### Select the energy scale

Use the calculation that produced the labels. For example, the hydrogen
reference is about $-1.117$ eV in `omat24` and $-13.446$ eV in `omol25`.
The bundled tables supply the following isolated-atom energies in eV.

| Table            | Reference calculation                  | Elements                                  |
| ---------------- | -------------------------------------- | ----------------------------------------- |
| `domain_cluster` | Method unspecified                     | Al, Si, Ni, Cu, Ru, Pd, Ag, Pt, Au        |
| `openmd`         | OpenMD, ABACUS PBE plane waves         | H through Bi                              |
| `mptraj`         | MPtraj, final VASP free energy `TOTEN` | H through Pu except Po, At, Rn, Fr and Ra |
| `omat24`         | OMat24                                 | H through Pu except Po, At, Rn, Fr and Ra |
| `omol25`         | OMol25, neutral ground-state atoms     | H through Bi                              |
| `omc25`          | OMC25                                  | H through Bk except Tb, Am and Cm         |
| `odac25`         | ODAC25                                 | H through Pu                              |

The four UMA tables `omat24`, `omol25`, `omc25` and `odac25` come from
fairchem, `configs/uma/training_release/element_refs/iso_atom_elem_refs.yaml`
(MIT license).

The OpenMD table uses the `!FINAL_ETOT_IS` energies from
`ABACUS_PBE_PW_atom_E0.json`. These non-spin-polarized ABACUS 3.9.0
PBE calculations used a 100 Ry plane-wave cutoff, a 30 Å cell and
Gaussian smearing of 0.01 Ry.

The La calculation did not converge. Verify this reference energy before
fitting systems that contain La.

For a custom reference, supply a dictionary keyed by element symbol, a
JSON file holding that dictionary, or a list in `type_map` order.
The input `training/water/reference.json` in the source examples reads
`training/water/e0.json` relative to the working directory. Run from
`examples/` and replace the illustrative values with energies from your
reference calculation before fitting production data.

An omitted, `null` or empty `model.preset_out_bias` mapping leaves every
output available for fitting. Naming `energy` selects a preset even if
the table is empty or has no entries in `type_map`. Supply a value for each
contributing type in training and validation. A zero is a valid energy.
A `null` entry leaves the type unassigned.
If a rare element is absent from the statistics sample, a missing
reference can surface when a later batch includes it. Extra table entries
outside `type_map` are ignored. For a prescribed output, unassigned types
absent from the data start with zero bias or keep their stored bias on fine-tuning.
The model stores the resolved values, so prediction does not require the
original file.

### Match the electronic state

For [charge and multiplicity conditioning](spin.md#frame-charge-and-spin-multiplicity),
an entry can specify `value`, `charge` and `multiplicity` together. For
example, the `omol25` entry for a neutral hydrogen atom uses
`{"value": -13.445584057373376, "charge": 0, "multiplicity": 2}`. If the
entry omits the state, provide `default_chg_spin`. The resolved reference
state stays with the model even if the default input state changes later.

`omol25` assigns each element its neutral ground-state multiplicity. An
ion or excited atom can have a learned energy difference from that value.
Atoms separated within a molecule still carry the whole frame's charge
and multiplicity. If these differ from their isolated reference states,
the separated molecule's energy need not equal the sum of the table values.

With [native spin](spin.md), an entry can also specify `spin`,
the magnitude of the reference moment in the units of the spin input.
By default each neutral ground-state unpaired electron contributes one
Bohr magneton. Supply an explicit moment for a type whose name is not an
element symbol. A different moment magnitude gives a learned energy
difference even in isolation.

### Share and transfer references

In [multi-task training](../../train/multi-task-training.md) put a common
`preset_out_bias` next to `model_dict` or specify it per branch. A branch
setting takes precedence. To reuse one table in a subset of branches,
name it in `shared_dict` and refer to that name from each branch.
Branches can share a fitting network while using different references.

[Fine-tuning](../../train/finetuning.md) uses the target model's table and
reference state. [Calibrating the bias](../../train/change-bias.md) changes the stored
offset, so verify the resulting isolated energies after calibration.

The energy, derivative and loss formulas are adapted from Zeng et al.
{cite:p}`Zeng_JChemPhys_2023_v159_p054801` under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
