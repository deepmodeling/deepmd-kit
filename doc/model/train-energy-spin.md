# Fit spin energy

To train an [energy model](train-energy.md) on magnetic configurations, supply atomic spin vectors, configure {ref}`spin <model/spin>` and select the `ener_spin` loss.

## Spin

The `deepspin` scheme introduces virtual types for all real atom types, including nonmagnetic ones. For `se_e2_a`, the model duplicates the per-type {ref}`sel <model[standard]/descriptor[se_e2_a]/sel>` list. Descriptors with mixed types keep the supplied neighbor count. Check that it covers the additional virtual sites.

Native spin uses only real atoms and retains every eligible neighbor
inside the cutoff. See [DPA4 and DPA4.5](dpa4.md#spin) or
[DPA4C](dpa4c.md#native-spin) for model-specific settings.

The [`se_e2_a` example](../../examples/spin/se_e2_a/input_torch.json) enables spin for the first atom type.

```json
{
  "spin": {
    "use_spin": [
      true,
      false
    ],
    "virtual_scale": [
      0.314
    ]
  }
}
```

The {ref}`use_spin <model/spin/use_spin>` list contains one Boolean per atom type or the indices of magnetic types in `type_map` order. For `deepspin`, {ref}`virtual_scale <model/spin/virtual_scale>` sets the virtual displacement per unit moment. Supply a single number, one value per type or one value per magnetic type. The virtual site of atom $i$ lies at $\mathbf r_i + \mathrm{virtual\_scale}_i \mathbf S_i$, where $\mathbf S_i$ is its magnetic moment.

The descriptors `se_e2_a`, `dpa1`, `dpa2`, and `dpa3` use the default
`deepspin` (virtual-atom) scheme. DPA4/SeZM and DPA4C use native spin.
Set `model.spin.scheme` to `native:soc` if the DFT training labels were
computed with spin–orbit coupling (SOC), and to `native:nonsoc` otherwise.
The setting follows the data; it does not add SOC to labels calculated
without it. `native` is shorthand for `native:soc`. See
[DPA4 spin](dpa4.md#spin) and [DPA4C native spin](dpa4c.md#native-spin) for
examples and equivalent spellings.

> [!NOTE]
> In the `deepspin` scheme, a virtual atom approaches its real atom as the
> moment approaches zero. Descriptors based on environment matrices use a
> nonzero {ref}`env_protection <model[standard]/descriptor[se_e2_a]/env_protection>`
> to regularize this short-distance geometry. Native DPA4/SeZM and DPA4C use
> smooth spin contractions at zero moment and do not use this virtual-atom
> protection parameter.

## Frame charge and spin multiplicity

Set `model.descriptor.add_chg_spin_ebd` to condition DPA3, DPA4 and DPA4C on frame charge and spin multiplicity. For NPY, store `[charge, multiplicity]` per frame in each `set.*/charge_spin.npy` array of shape `(nframes, 2)`. For [LMDB training](../data/system.md#lmdb-datasets), encode each frame’s `charge_spin` as a NumPy vector of shape `(2,)` with `type` (dtype), `shape`, and `data` (raw bytes). The values `[-1, 3]` represent charge −1 and multiplicity 3.

Per-atom spin vectors are a separate input. Set `model.descriptor.default_chg_spin` for missing values, for example `[0, 1]` for a neutral singlet. LMDB sets `find_charge_spin` to 1 for a default-filled value. An explicit zero flag can mark a stored value unavailable. See the [LAMMPS keyword](../third-party/lammps-command.md).

## Spin Loss

The spin loss function $L$ for training energy is given by

$$L = p_e L_e + p_{fr} L_{fr} + p_{fm} L_{fm} + p_v L_v$$

where $L_e$, $L_{fr}$, $L_{fm}$ and $L_v$ denote the loss in energy, atomic force, magnetic force and virial, respectively. $p_e$, $p_{fr}$, $p_{fm}$ and $p_v$ give the prefactors of the energy, atomic force, magnetic force and virial losses.

By default, the energy and virial losses are normalized by the number of atoms $N$. When **intensive loss normalization** is enabled, these terms are instead normalized by $N^2$. For the energy loss, this converts it to the square of the per-atom energy error:

```math
    L_E^{\text{intensive}}(\boldsymbol{x};\boldsymbol{\theta})=\left(\frac{E(\boldsymbol{x};\boldsymbol{\theta})-E^*}{N}\right)^2 = \frac{1}{N^2}(E(\boldsymbol{x};\boldsymbol{\theta})-E^*)^2,
```

and similarly for the virial loss:

```math
    L_\Xi^{\text{intensive}}(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{9N^2}\sum_{\alpha,\beta=1}^{3}(\Xi_{\alpha\beta}(\boldsymbol{x};\boldsymbol{\theta})-\Xi_{\alpha\beta}^*)^2.
```

Intensive normalization ensures the loss scale remains consistent across systems with different numbers of atoms $N$, which is highly recommended for multi-task learning.

The prefactors vary linearly with the learning rate. Taking the atomic force prefactor for example, at training step $t$, it is given by

$$p_{fr}(t) = p_{fr}^0 \frac{ \alpha(t) }{ \alpha(0) } + p_{fr}^\infty ( 1 - \frac{ \alpha(t) }{ \alpha(0) })$$

Here $\alpha(t)$ is the learning rate at step $t$. The weights $p_{fr}^0$ and $p_{fr}^\infty$ correspond to {ref}`start_pref_fr <loss[ener_spin]/start_pref_fr>` and {ref}`limit_pref_fr <loss[ener_spin]/limit_pref_fr>`. Use suffixes `e`, `fr`, `fm` and `v` for energy, atomic force, magnetic force and virial.

```json
{
  "loss": {
    "type": "ener_spin",
    "start_pref_e": 0.02,
    "limit_pref_e": 1,
    "start_pref_fr": 1000,
    "limit_pref_fr": 1.0,
    "start_pref_fm": 10000,
    "limit_pref_fm": 10.0,
    "start_pref_v": 0,
    "limit_pref_v": 0,
    "loss_func": "mse",
    "intensive_ener_virial": false
  }
}
```

The {ref}`loss_func <loss[ener_spin]/loss_func>` option specifies the type of loss function to use. Two options are available:

- `"mse"` (default): Mean Squared Error (L2 loss). This is the standard loss function that penalizes large errors more heavily.
- `"mae"`: Mean Absolute Error (L1 loss). This loss function is less sensitive to outliers and may be preferred when the training data contains occasional large errors.

When using `loss_func="mse"`, the training will output `rmse_e`, `rmse_fr`, `rmse_fm`, `rmse_v` metrics (root mean square errors). When using `loss_func="mae"`, the training will output `mae_e`, `mae_fr`, `mae_fm`, `mae_v` metrics (mean absolute errors).

The {ref}`intensive_ener_virial <loss[ener_spin]/intensive_ener_virial>` option (default is `false`) controls the normalization of the energy and virial loss terms when `loss_func="mse"`. If set to `true`, these terms are normalized by $1/N^2$ (intensive), ensuring the loss scale is independent of the system size $N$. If `false`, the legacy $1/N$ normalization is used.

To omit virial supervision, set the virial prefactors {ref}`start_pref_v <loss[ener_spin]/start_pref_v>` and {ref}`limit_pref_v <loss[ener_spin]/limit_pref_v>` to 0.

For symmetric stress or virial labels, set `loss.symm_virial` to `true`. This supervises only the symmetric virial. The default is `false`. Training validation inherits the setting. Use
`dp test --symm-virial` for the same comparison in a separate evaluation.
See [symmetric virial labels](train-energy.md#symmetric-virial-labels).

## Data format

Store spin vectors and magnetic forces separately. A system with both labels can contain the following files.

```
type.raw
set.*/box.npy
set.*/coord.npy
set.*/spin.npy
set.*/energy.npy
set.*/force.npy
set.*/force_mag.npy
set.*/virial.npy
```

In addition to the [standard data](../data/system.md), provide the following vectors in coordinate order. Use zero vectors for nonmagnetic atoms.

| File            | Property                                                 | Unit                | Shape                  |
| --------------- | -------------------------------------------------------- | ------------------- | ---------------------- |
| `spin.npy`      | Magnetic moment                                          | $\mu_B$             | `(nframes, natoms, 3)` |
| `force_mag.npy` | Negative derivative of energy with respect to the moment | $\mathrm{eV}/\mu_B$ | `(nframes, natoms, 3)` |
