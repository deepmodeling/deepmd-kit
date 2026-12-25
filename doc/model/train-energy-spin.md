# Fit spin energy {{ tensorflow_icon }} {{ pytorch_icon }} {{ dpmodel_icon }}

> [!NOTE]
> **Supported backends**: TensorFlow {{ tensorflow_icon }}, PyTorch-TorchScript and
> PyTorch-Exportable {{ pytorch_icon }}, DP {{ dpmodel_icon }}

To train a model that takes additional spin information as input, you only need to modify the following sections to define the spin-specific settings,
keeping other sections the same as the normal energy model's input script.

> [!WARNING]
> Note that when adding spin into the model, there will be some implicit modifications automatically done by the program:
>
> - In the TensorFlow backend, the `se_e2_a` descriptor will treat those atom types with spin as new (virtual) types,
>   and duplicate their corresponding selected numbers of neighbors ({ref}`sel <model[standard]/descriptor[se_e2_a]/sel>`) from their real atom types.
> - In the PyTorch-TorchScript and PyTorch-Exportable backends, descriptors
>   using the `deepspin` (virtual-atom) scheme add virtual types for all atom
>   types, with or without spin.
>   The `se_e2_a` descriptor will thus double the {ref}`sel <model[standard]/descriptor[se_e2_a]/sel>` list,
>   while in other descriptors with mixed types (such as `dpa1` or `dpa2`), the sel number will not be changed for clarity.
>   If you are using descriptors with mixed types, to achieve better performance,
>   you should manually extend your sel number (maybe double) depending on the balance between performance and efficiency.
>
> Native spin in DPA4/SeZM and DPA4C uses only real atoms, so it requires no
> virtual-type or neighbor-count adjustment. In PyTorch-Exportable, the native
> graph neighbor search retains every edge within the cutoff.

## Spin

The spin settings are given by the {ref}`spin <model/spin>` section, which sets the magnetism for each type of atoms as described in the following sections.

> [!NOTE]
> Note that the construction of spin settings is different between TensorFlow
> and PyTorch-TorchScript/PyTorch-Exportable/DP.

### Spin settings in TensorFlow

The implementation in TensorFlow only supports `se_e2_a` descriptor. See examples in `$deepmd_source_dir/examples/spin/se_e2_a/input_tf.json`, the {ref}`spin <model/spin>` section is defined as the following:

```json
    "spin" : {
        "use_spin":         [true, false],
        "virtual_len":      [0.4],
        "spin_norm":        [1.2737],
    },
```

- {ref}`use_spin <model/spin[ener_spin]/use_spin>` is a list of boolean values indicating whether to use atomic spin for each atom type.
  True for spin and False for not. The index of this option matches option `type_map <model/type_map>`.
- {ref}`virtual_len <model/spin[ener_spin]/virtual_len>` specifies the distance between virtual atom and the belonging real atom.
- {ref}`spin_norm <model/spin[ener_spin]/spin_norm>` gives the magnitude of the magnetic moment for each magnatic atom.

### Spin settings in PyTorch-TorchScript/PyTorch-Exportable/DP

In PyTorch-TorchScript/PyTorch-Exportable/DP, the spin implementation is more flexible and
so far supports the following descriptors:

- `se_e2_a`
- `dpa1`(`se_atten`)
- `dpa2`
- `dpa3`
- `dpa4`
- `dpa4c` (native scheme in PyTorch-Exportable/DP)

See `se_e2_a` examples in `$deepmd_source_dir/examples/spin/se_e2_a/input_torch.json`, the {ref}`spin <model/spin>` section is defined as the following with a much more clear interface:

```json
    "spin": {
      "use_spin": [true, false],
      "virtual_scale": [0.3140]
    },
```

- {ref}`use_spin <model/spin[ener_spin]/use_spin>` is a list of boolean values indicating whether to use atomic spin for each atom type, or a list of type indexes that use atomic spin.
  The index of this option matches option `type_map <model/type_map>`.
- {ref}`virtual_len <model/spin[ener_spin]/virtual_scale>` defines the scaling factor to determine the virtual distance
  between a virtual atom representing spin and its corresponding real atom
  for each atom type with spin. This factor is defined as the virtual distance
  divided by the magnitude of atomic spin for each atom type with spin.
  The virtual coordinate is defined as the real coordinate plus spin * virtual_scale.
  List of float values with shape of `ntypes` or `ntypes_spin` or one single float value for all types,
  only used when {ref}`use_spin <model/spin[ener_spin]/use_spin>` is True for each atom type.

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

Set `model.descriptor.add_chg_spin_ebd` to condition DPA3 and DPA4 on frame charge and spin multiplicity. For NPY, store `[charge, multiplicity]` per frame in each `set.*/charge_spin.npy` array of shape `(nframes, 2)`. For [LMDB training on JAX, PyTorch or PyTorch Exportable](../data/system.md#lmdb-datasets), encode each frame’s `charge_spin` as a NumPy vector of shape `(2,)` with `type` (dtype), `shape`, and `data` (raw bytes). The values `[-1, 3]` represent charge −1 and multiplicity 3.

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

The prefectors may not be a constant, rather it changes linearly with the learning rate. Taking the atomic force prefactor for example, at training step $t$, it is given by

$$p_{fr}(t) = p_{fr}^0 \frac{ \alpha(t) }{ \alpha(0) } + p_{fr}^\infty ( 1 - \frac{ \alpha(t) }{ \alpha(0) })$$

where $\alpha(t)$ denotes the learning rate at step $t$. $p_{fr}^0$ and $p_{fr}^\infty$ specifies the $p_f$ at the start of the training and at the limit of $t \to \infty$ (set by {ref}`start_pref_fr <loss[ener_spin]/start_pref_fr>` and {ref}`limit_pref_f <loss[ener_spin]/limit_pref_fr>`, respectively), i.e.

```math
pref_fr(t) = start_pref_fr * ( lr(t) / start_lr ) + limit_pref_fr * ( 1 - lr(t) / start_lr )
```

The {ref}`loss <loss>` section in the `input.json` is

```json
    "loss" :{
	"type":		        "ener_spin",
	"start_pref_e":	    0.02,
	"limit_pref_e":	    1,
	"start_pref_fr":	1000,
    "limit_pref_fr":	1.0,
	"start_pref_fm":	10000,
	"limit_pref_fm":	10.0,
	"start_pref_v":	    0,
	"limit_pref_v":	    0,
	"loss_func":	    "mse",
	"intensive_ener_virial":	    false
    },

```

The options {ref}`start_pref_e <loss[ener_spin]/start_pref_e>`, {ref}`limit_pref_e <loss[ener_spin]/limit_pref_e>`, {ref}`start_pref_fr <loss[ener_spin]/start_pref_fr>`, {ref}`limit_pref_fm <loss[ener_spin]/limit_pref_fm>`, {ref}`start_pref_v <loss[ener_spin]/start_pref_v>` and {ref}`limit_pref_v <loss[ener_spin]/limit_pref_v>` determine the start and limit prefactors of energy, atomic force, magnatic force and virial, respectively.

The {ref}`loss_func <loss[ener_spin]/loss_func>` option specifies the type of loss function to use. Two options are available:

- `"mse"` (default): Mean Squared Error (L2 loss). This is the standard loss function that penalizes large errors more heavily.
- `"mae"`: Mean Absolute Error (L1 loss). This loss function is less sensitive to outliers and may be preferred when the training data contains occasional large errors.

When using `loss_func="mse"`, the training will output `rmse_e`, `rmse_fr`, `rmse_fm`, `rmse_v` metrics (root mean square errors). When using `loss_func="mae"`, the training will output `mae_e`, `mae_fr`, `mae_fm`, `mae_v` metrics (mean absolute errors).

The {ref}`intensive_ener_virial <loss[ener_spin]/intensive_ener_virial>` option (default is `false`) controls the normalization of the energy and virial loss terms when `loss_func="mse"`. If set to `true`, these terms are normalized by $1/N^2$ (intensive), ensuring the loss scale is independent of the system size $N$. If `false`, the legacy $1/N$ normalization is used.

If one does not want to train with virial, then he/she may set the virial prefactors {ref}`start_pref_v <loss[ener_spin]/start_pref_v>` and {ref}`limit_pref_v <loss[ener_spin]/limit_pref_v>` to 0.

For symmetric stress or virial labels, set `loss.symm_virial` to `true` in
PyTorch Exportable or JAX training. This supervises only the symmetric virial;
the default is `false`. Training validation inherits the setting. Use
`dp test --symm-virial` for the same comparison in a separate evaluation.
See [symmetric virial labels](train-energy.md#symmetric-virial-labels).

## Data format

> [!NOTE]
> Note that the spin data format is different between TensorFlow and
> PyTorch-TorchScript/PyTorch-Exportable/DP.

### Spin data format in TensorFlow

In the TensorFlow backend, the spin system data format may contain the following files:

```
type.raw
set.*/box.npy
set.*/coord.npy
set.*/energy.npy
set.*/force.npy
set.*/virial.npy
```

For TensorFlow, list magnetic elements first in `type_map`. In `type.raw`, number the real types in that order, then append the virtual types in the same order as their magnetic elements. Omit `type_map.raw`. For example, with magnetic Ni and nonmagnetic O, use 0 for Ni, 1 for O and 2 for virtual Ni.

This system contains `Nframes` frames with the same atom number `Natoms` and magnetic atom number `Nspins`, the total number of element and virtual types contained in all frames is `Ntypes`. The `box` and `energy` files are the same as those in [standard formats](../data/system.md). The `type` file contains the types of both real atoms and virtual atoms. In `coord` and `force` files, virtual atomic coordinates are integrated with real atomic coordinates, and magnetic forces are combined with atomic forces. Specifically, magnetic forces are obtained from [DeltaSpin](https://github.com/caizefeng/DeltaSpin) and virtual atomic coordinates are given by:

$$\bm{R}_{i^p} = \bm{R}_i + \frac{\eta_{\zeta_i}}{\mu_{\vert \bm{S}_i \vert}} \cdot \bm{S}_i$$

where $\bm{R}_{i^p}$, $\bm{R}_i$, and $\bm{S}_i$ denote the virtual atomic coordinate, atomic coordinate and spin, respectively. $\eta_{\zeta_i}$ and $\mu_{\vert \bm{S}_i \vert}$ correspond to the `virtual_len` and `spin_norm` defined in [spin settings](#spin-settings-in-tensorflow).

We list the details about spin system data format in TensorFlow backend:

| ID     | Property                   | Raw file   | Unit | Shape                           | Description                                                                                                                                               |
| ------ | -------------------------- | ---------- | ---- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| type   | Atom type indexes          | type.raw   | \\   | Natoms + Nspins                 | Integers that start with 0. The first `Natoms` entries represent real atom types, followed by `Nspins` entries representing virtual atom types.           |
| coord  | Coordinates                | coord.raw  | Å    | Nframes * (Natoms + Nspins) * 3 | The first `3 \* Natoms` columns represent the coordinates of real atoms, followed by `3 \* Nspins` columns representing the coordinates of virtual atoms. |
| box    | Boxes                      | box.raw    | Å    | Nframes * 3 * 3                 | in the order `XX XY XZ YX YY YZ ZX ZY ZZ`                                                                                                                 |
| energy | Frame energies             | energy.raw | eV   | Nframes                         |                                                                                                                                                           |
| force  | Atomic and magnetic forces | force.raw  | eV/Å | Nframes * (Natoms + Nspins) * 3 | The first `3 \* Natoms` columns represent atomic forces, followed by `3 \* Nspins` columns representing magnetic forces.                                  |
| virial | Frame virial               | virial.raw | eV   | Nframes * 9                     | in the order `XX XY XZ YX YY YZ ZX ZY ZZ`                                                                                                                 |

### Spin data format in PyTorch-TorchScript/PyTorch-Exportable/DP

In the PyTorch-TorchScript, PyTorch-Exportable, and DP backends, spin and magnetic forces
are listed in separate files, and the data format may contain the following
files:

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

This system contains `Nframes` frames with the same atom number `Natoms`, the total number of element contained in all frames is `Ntypes`. Most files are the same as those in [standard formats](../data/system.md), here we only list the distinct ones:

| ID             | Property         | Raw file      | Unit    | Shape                | Description                                                         |
| -------------- | ---------------- | ------------- | ------- | -------------------- | ------------------------------------------------------------------- |
| spin           | Magnetic moments | spin.raw      | $\mu_B$ | Nframes * Natoms * 3 | Spin for magnetic atoms and zero for non-magnetic atoms.            |
| magnetic force | Magnetic forces  | force_mag.raw | eV/Å    | Nframes * Natoms * 3 | Magnetic forces for magnetic atoms and zero for non-magnetic atoms. |
