# Fit energy Hessian

Hessian supervision uses the second derivatives of energy with respect to Cartesian coordinates as labels.
Choose full-matrix supervision or [Hessian-vector products](#hessian-vector-products).

## Energy Hessian Loss

Set {ref}`start_pref_h <loss[ener]/start_pref_h>` and {ref}`limit_pref_h <loss[ener]/limit_pref_h>` in the energy loss.
Omit `hvp` to train on all matrix entries. The full-matrix loss supports `"loss_func": "mse"` and `"loss_func": "mae"`.
Supply a Hessian for every training and validation frame of the supervised task. Other tasks may use ordinary energy and force labels.

```json
{
  "loss": {
    "type": "ener",
    "start_pref_e": 0.02,
    "limit_pref_e": 1,
    "start_pref_f": 1000,
    "limit_pref_f": 1,
    "start_pref_v": 0,
    "limit_pref_v": 0,
    "start_pref_h": 10,
    "limit_pref_h": 1
  }
}
```

The loss type `"ener_hess"` is an alias of `"ener"`.

Set either Hessian prefactor to a nonzero value to enable supervision. The weight follows the learning-rate schedule. Set both prefactors to zero to disable the term.

The options {ref}`start_pref_e <loss[ener]/start_pref_e>`, {ref}`limit_pref_e <loss[ener]/limit_pref_e>`, {ref}`start_pref_f <loss[ener]/start_pref_f>`, {ref}`limit_pref_f <loss[ener]/limit_pref_f>`, {ref}`start_pref_v <loss[ener]/start_pref_v>` and {ref}`limit_pref_v <loss[ener]/limit_pref_v>` determine the start and limit prefactors of energy, force, and virial, respectively.

If one does not want to train with virial, set the virial prefactors {ref}`start_pref_v <loss[ener]/start_pref_v>` and {ref}`limit_pref_v <loss[ener]/limit_pref_v>` to 0.

## Hessian-vector products

Use `dp train input.json` with a differentiable graph energy model such as `dpa4.5-nano-v20261111` or `dpa4c-mini-v20261111`.
HVP training requires a nonmagnetic model without atom exclusions.
Each training and validation frame for this task needs a full `hessian` label in LMDB, flattened in row-major Cartesian order with the same atom order as `coord`.
For a frame with `N` atoms, store `(3N)²` entries in eV/Å².

Set `num_probes` to a positive integer. This example uses two random sign vectors per frame.

```json
{
  "loss": {
    "type": "ener",
    "start_pref_h": 1,
    "limit_pref_h": 1,
    "hvp": {
      "method": "exact",
      "num_probes": 2
    }
  }
}
```

`"hvp": {}` uses exact derivatives and one probe.
For centered force differences, use `"hvp": {"method": "finite_difference", "displacement": 0.001}`.
The displacement is a positive length in Å per Cartesian component. Both methods retain energy, force and virial supervision at the original coordinates.

Finite differences require both displaced forces to come from the same energy function.
Set `moe.mat_prob` to 0 for element-specific experts. In every Uni-Mol descriptor, set `dropout`, `emb_dropout`, `attention_dropout` and `activation_dropout` to 0.

Training resamples the probes on each draw. Validation uses fixed probes per frame.
The projected term always uses squared errors, even with MAE or Huber loss on other labels.
`rmse_hvp` reports the square root of the projected estimate of the mean squared Hessian error, with equal weight per frame.

## Hessian Data Format

For full-matrix training, store the matrices in `hessian.npy`. LMDB datasets also accept the flattened `hessian` field, including systems of different sizes. Both formats use row-major order and the same atom order as the coordinates.

```
type.raw
set.*/box.npy
set.*/coord.npy
set.*/energy.npy
set.*/force.npy
set.*/hessian.npy
```

This system contains `Nframes` frames with the same atom number `Natoms`, the total number of elements contained in all frames is `Ntypes`. Most files are the same as those in [standard formats](../data/system.md), here we only list the distinct ones:

| ID      | Property         | Raw file    | Unit   | Shape                               | Description                                             |
| ------- | ---------------- | ----------- | ------ | ----------------------------------- | ------------------------------------------------------- |
| hessian | Hessian matrices | hessian.npy | eV/Å^2 | Nframes * (Natoms * 3 * Natoms * 3) | Second-order derivatives of energies w.r.t coordinates. |

Note that the `hessian.npy` should contain the **full** Hessian matrices with shape of `(3Natoms * 3Natoms)` for each frame, rather than the upper or lower triangular matrices with shape of `(3Natoms * (3Natoms + 1) / 2)` for each frame.

## Train the Model

Use the same training command as for an energy model. `training.enable_compile` applies to the Hessian calculation as well.

```bash
dp train input.json
```

To start from a pretrained energy model, use `--finetune`:

```bash
dp train input.json --finetune pretrained_energy.pt
```

Check `lcurve.out` for `rmse_h` with full-matrix MSE training or `rmse_hvp` with projected training.

## Test the Model

A differentiable energy checkpoint (`.pt`) can calculate a Hessian without Hessian training. Request it for one evaluation with `hessian=True`:

```python
from deepmd.infer import DeepPot

dp = DeepPot("model.pt")
energy, force, virial, hessian = dp.eval(coords, cells, atom_types, hessian=True)
```

The Hessian is the last result, including when `atomic=True`. It has shape `(nframes, 3 * natoms, 3 * natoms)` in eV/Å², with x, y and z consecutive for each atom. Padded rows and columns are zero.
Set `DP_COMPILE_INFER=1` to compile this evaluation. Compilation requires a traceable model. For two-sided `se_e2_a` embeddings, use eager execution.
Frozen `.pt2` and `.pte` models do not support on-demand Hessians.

`dp test` evaluates Hessians for labeled frames when the model supports them.

```bash
dp test -m model.pt -s test_system -d results
```

The file `results.h.out` contains reference and predicted Hessians for labeled frames.

Each row contains a reference entry followed by the corresponding prediction:

```
# frame - 0: data_h pred_h (3Na*3Na matrix in row-major order)
5.897392891323943331e+01 2.909700516268236825e+01
-7.682282297964052376e+00 2.535680817045881774e+00
-1.266442953072092514e+01 -2.127310638041492652e+01
5.442541716174009031e-02 7.202825779190234756e-02
5.198263170894957939e-05 -8.110080221576332349e-02
7.443552765043950914e-02 -2.248597801730128215e-02
1.029910175689553675e+00 1.938646932394622047e-03
1.213862217511276764e+00 5.344132558814301825e-02
-1.221943904909605250e+00 1.602557574981743893e-01
```

The full Hessian matrices are stored in a flattened form in the row-major order. Here, `n_hess` is the total number of Hessian matrix elements across all frames, calculated as:

```math
n_\text{hess} = \sum_{i} 3N_{\text{atom}, i}*3N_{\text{atom}, i}
```

where $N_{\text{atom}, i}$ represents the number of atoms in the $i^{\text{th}}$ frame.
