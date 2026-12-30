# Fit energy {{ tensorflow_icon }} {{ pytorch_icon }} {{ jax_icon }} {{ paddle_icon }} {{ dpmodel_icon }}

> [!NOTE]
> **Supported backends**: TensorFlow and TensorFlow 2
> {{ tensorflow_icon }}, PyTorch-TorchScript and PyTorch-Exportable {{ pytorch_icon }}, JAX
> {{ jax_icon }}, Paddle {{ paddle_icon }}, DP {{ dpmodel_icon }}

In this section, we will take `$deepmd_source_dir/examples/water/se_e2_a/input.json` as an example of the input file.

## Theory

In the DP model, we let the fitting network $\mathcal{F}_ 0$ maps the descriptor $\mathcal{D}^i$ to a scalar, where the subscript $0$ means that the output is a zero-order tensor (i.e. scalar). The model can then be used to predict the total potential energy of the system by

```math
    E  =  \sum_i E_i = \sum_i \mathcal F_0 (\mathcal D^i),
```

where the output of the fitting network is treated as the atomic potential energy contribution, i.e. $E_i$.
The output scalar can also be treated as other scalar properties defined on an atom, for example, the partial charge of atom $i$.

In some cases, atomic-specific or frame-specific parameters, such as electron temperature, may be treated as extra input to the fitting network.
We denote the atomic and frame-specific parameters by $\boldsymbol{P}^i\in \mathbb{R}^{N_p}$ (with $N_p$ being the dimension) and $\boldsymbol{Q}\in \mathbb{R}^{N_q}$ (with $N_q$ being the dimension), respectively.

```math
    E_i=\mathcal{F}_0(\{\mathcal{D}^i, \boldsymbol{P}^i, \boldsymbol Q\}).
```

The atomic force $\boldsymbol{F}_ {i}$ and the virial tensor $\boldsymbol{\Xi} = (\Xi_{\alpha\beta})$ (if PBC is applied) can be derived from the potential energy $E$:

```math
    F_{i,\alpha}=-\frac{\partial E}{\partial r_{i,\alpha}},
```

```math
    \Xi_{\alpha\beta}=-\sum_{\gamma} \frac{\partial E}{\partial h_{\gamma\alpha}} h_{\gamma\beta},
```

where $r_{i,\alpha}$ and $F_{i,\alpha}$ denotes the $\alpha$-th component of the coordinate and force of atom $i$. $h_{\alpha\beta}$ is the $\beta$-th component of the $\alpha$-th basis vector of the simulation region.

The properties $\eta$ of the energy loss function could be energy $E$, force $\boldsymbol{F}$, virial $\boldsymbol{\Xi}$, relative energy $\Delta E$, or any combination among them, and the loss functions of them are

```math
    L_E(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{N}(E(\boldsymbol{x};\boldsymbol{\theta})-E^*)^2,
```

```math
    L_F(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{3N}\sum_{k=1}^{N}\sum_{\alpha=1}^3(F_{k,\alpha}(\boldsymbol{x};\boldsymbol{\theta})-F_{k,\alpha}^*)^2,
```

```math
    L_\Xi(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{9N}\sum_{\alpha,\beta=1}^{3}(\Xi_{\alpha\beta}(\boldsymbol{x};\boldsymbol{\theta})-\Xi_{\alpha\beta}^*)^2,
```

```math
    L_{\Delta E}(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{N}({\Delta E}(\boldsymbol{x};\boldsymbol{\theta})-{\Delta E}^*)^2,
```

where $F_{k,\alpha}$ is the $\alpha$-th component of the force on atom $k$, and the superscript $\ast$ indicates the label of the property that should be provided in advance.
Using $N$ ensures that each loss of fitting property is averaged over atomic contributions before they contribute to the total loss by weight.

By default, the energy and virial losses are normalized by the number of atoms $N$ as shown above. When **intensive loss normalization** is enabled, these terms are instead normalized by $N^2$. For the energy loss, this converts it to the square of the per-atom energy error:

```math
    L_E^{\text{intensive}}(\boldsymbol{x};\boldsymbol{\theta})=\left(\frac{E(\boldsymbol{x};\boldsymbol{\theta})-E^*}{N}\right)^2 = \frac{1}{N^2}(E(\boldsymbol{x};\boldsymbol{\theta})-E^*)^2,
```

and similarly for the virial loss:

```math
    L_\Xi^{\text{intensive}}(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{9N^2}\sum_{\alpha,\beta=1}^{3}(\Xi_{\alpha\beta}(\boldsymbol{x};\boldsymbol{\theta})-\Xi_{\alpha\beta}^*)^2.
```

Intensive normalization makes the loss magnitudes independent of the system size $N$ (assuming per-atom errors are consistent), which is crucial for multi-task training involving datasets with varying system sizes to prevent larger systems from dominating the training process.

If part of atoms is more important than others, for example, certain atoms play an essential role when calculating free energy profiles or kinetic isotope effects, the MSE of atomic forces with prefactors $q_{k}$ can also be used as the loss function:

```math
    L_F^p(\mathbf{x};\boldsymbol{\theta})=\frac{1}{3N}\sum_{k=1}^{N} \sum_{\alpha} q_{k} (F_{k,\alpha}(\mathbf{x};\boldsymbol{\theta})-F_{k,\alpha}^*)^2.
```

The atomic forces with larger prefactors will be fitted more accurately than those in other atoms.

If some forces are quite large, for example, forces can be greater than 60 eV/Å in high-temperature reactive simulations, one may also prefer the force loss is relative to the magnitude:

```math
    L^r_F(\boldsymbol{x};\boldsymbol{\theta})=\frac{1}{3N}\sum_{k=1}^{N}\sum_\alpha \left(\frac{F_{k,\alpha}(\boldsymbol{x};\boldsymbol{\theta})-F_{k,\alpha}^*}{\lvert\boldsymbol{F}^\ast_k\lvert + \nu}\right)^2.
```

where $\nu$ is a small constant used to protect
an atom where the magnitude of $\boldsymbol{F}^\ast_k$ is small from having a large $L^r_F$.
Benefiting from the relative force loss, small forces can be fitted more accurately.[^1]

## The fitting network

The construction of the fitting net is given by section {ref}`fitting_net <model[standard]/fitting_net>`

```json
	"fitting_net" : {
	    "neuron":		[240, 240, 240],
	    "resnet_dt":	true,
	    "seed":		1
	},
```

- {ref}`neuron <model[standard]/fitting_net[ener]/neuron>` specifies the size of the fitting net. If two neighboring layers are of the same size, then a [ResNet architecture](https://arxiv.org/abs/1512.03385) is built between them.
- If the option {ref}`resnet_dt <model[standard]/fitting_net[ener]/resnet_dt>` is set to `true`, then a timestep is used in the ResNet.
- {ref}`seed <model[standard]/fitting_net[ener]/seed>` gives the random seed that is used to generate random numbers when initializing the model parameters.

## Isolated-atom energy reference

An atom without neighbors should contribute a known energy, for example the
isolated-atom energy of the reference calculation, so that the dissociation
limit of the model is pinned. Two model options provide this together:

- `preset_out_bias` fixes the energy bias of every element to a given value
  instead of fitting it from the data. The value may name a bundled table of
  isolated-atom energies, be given as a dictionary keyed by element symbol, be
  read from a JSON file holding such a dictionary, or be listed per type of
  the `type_map`. Every element that occurs in the training data must be
  assigned; elements of a table that are not in the `type_map` are ignored.
  The elements that occur in the data are collected from the batches sampled
  for the statistics, or from every frame with `data_stat_full`. An assigned
  output takes no statistics: elements absent from the data get a zero bias
  when the model is initialized and keep their bias when it is fine-tuned,
  and the output std keeps its stored value.
- `vacuum_ref` in the fitting network references the network output of every
  atom to the output the same network gives an isolated atom of the same type,
  under the same frame parameters, atomic parameters and case embedding. With
  it, the energy of an atom without neighbors is exactly its bias, whatever the
  network parameters are, so the preset value is the isolated-atom energy. The
  reference applies to an output whose bias `preset_out_bias` fixes; an output
  whose bias is fitted from the data keeps the plain network output. It cannot
  be combined with the fitting option `atom_ener`.

```json
{
  "model": {
    "type_map": [
      "O",
      "H"
    ],
    "preset_out_bias": {
      "energy": "omat24"
    },
    "fitting_net": {
      "vacuum_ref": true
    }
  }
}
```

`omat24` is one of the bundled tables of isolated-atom energies in eV:

| Name             | Reference calculation | Elements                                  |
| ---------------- | --------------------- | ----------------------------------------- |
| `domain_cluster` | Domain_cluster        | 9: Al, Si, Ni, Cu, Ru, Pd, Ag, Pt, Au     |
| `openmd`         | OpenMD, ABACUS PBE PW | 83, H to Bi                               |
| `mptraj`         | MPtraj                | 89, H to Pu without Po, At, Rn, Fr and Ra |
| `omat24`         | OMat24                | 89, H to Pu without Po, At, Rn, Fr and Ra |
| `omol25`         | OMol25, neutral atoms | 83, H to Bi                               |
| `omc25`          | OMC25                 | 94, H to Bk without Tb, Am and Cm         |
| `odac25`         | ODAC25                | 94, H to Pu                               |

The `mptraj` table uses the final VASP `free energy TOTEN`, in eV.

The `omat24`, `omol25`, `omc25` and `odac25` tables are the isolated-atom
reference energies of the UMA training tasks published with fairchem
(`configs/uma/training_release/element_refs/iso_atom_elem_refs.yaml`, MIT
license).

The `openmd` table contains the OpenMD ABACUS PBE plane-wave atomic
reference energies from `ABACUS_PBE_PW_atom_E0.json` (H to Bi), in eV.
Use `"preset_out_bias": {"energy": "openmd"}` to select it.
These are ABACUS 3.9.0 `!FINAL_ETOT_IS` values calculated with the OpenMD
UPF pseudopotentials, a 100 Ry cutoff, a 30 Angstrom cubic cell, Gamma-point
sampling, `nspin=1`, no SOC, and Gaussian smearing of 0.01 Ry.
They are finite-smearing, non-spin-polarized references, rather than
spin-polarized free-atom ground-state energies. The La value
(-950.8377156904378 eV) is the accepted final-step energy after 120 SCF
iterations; its final density residual was 1.2043e-7 against a target of
1e-8. The other 82 elements met that SCF threshold.

The `domain_cluster` table contains the supplied Domain_cluster atomic energy
reference biases in eV for Al, Si, Ni, Cu, Ru, Pd, Ag, Pt, and Au. Select it
with `"preset_out_bias": {"energy": "domain_cluster"}`. Elements outside these
nine entries are unassigned; every element present in the training data must
have a reference value.

Each table is on the energy scale of its own reference calculation
(the OMat24 table gives H = -1.117 eV, the OMol25 table H = -13.446 eV), so a
model takes the table of the calculation that produced its training data. A
table of another reference calculation is given as a JSON file
mapping element symbols to energies in eV, for instance `"energy": "e0.json"`
with the file holding `{"O": -432.0, "H": -13.6}`; the path is relative to the
working directory. In every form the table is resolved once when the input is
processed and its values are stored in the model, so a trained model depends
neither on the file nor on the bundled data.

In multi-task training `preset_out_bias` is given in each branch, so a branch
trained on another reference calculation names its own table; written once next
to `model_dict`, it applies to every branch that does not set its own. A table
used by some of the branches is defined once in `shared_dict` and named in
those branches, e.g. `"preset_out_bias": "my_bias"`. A branch without a table
takes its bias from the statistics and keeps the plain network output even when
it shares a fitting network with `vacuum_ref`: the shared network then
represents the same binding energy in every branch, the branches differ by a
constant per element that the case embedding carries, and the isolated-atom
energies of the branches with a table stay exactly their presets.
`examples/water/dpa4/input_e0.json` and
`examples/water/dpa4/input_multitask_e0.json` show the single-task and the
multi-task setup on the water example, whose reference calculation is not one
of the bundled tables: the first reads the table from `e0.json` next to the
input, the second gives every branch an explicit dictionary.

With charge/spin conditioning (`add_chg_spin_ebd`) the condition of the
reference atom comes from the table. A table computed from one electronic
state of every element names that state per element with `charge` and
`multiplicity`; a table computed under one common setting names none, and
every element with a preset energy is then referenced to `default_chg_spin`.
An atom without neighbors in the condition of its reference atom has exactly
its preset energy. A type with a preset energy but no condition of its own and
no `default_chg_spin` is an error, while a type without a preset energy needs
none, which lets a table of a subset of the elements sit on a type map of all
of them; an atom of such a type that occurs in the data is an error when the
model is built or when the data are read.

The bundled `omol25` table is configured with the neutral ground state of each
atom (charge zero and the Hund multiplicity), which is the convention of the
UMA reference it holds, and an isolated ion or excited atom is a learned
difference from it. The materials tables (`omat24`, `omc25`, `odac25`,
`openmd`, `mptraj`) name no condition, and their isolated atoms are pinned at
the table values when `default_chg_spin` is the condition their data take.

The resolved condition belongs to the model. When an element's entry names
none, it is filled in from `default_chg_spin` once, when the model is built,
and stored with the preset; a later change of the default condition, such as
the one `moe-merge --charge-spin` writes, does not move the reference. An
element the table does not assign has no reference atom and keeps no stored
condition, so a later preset names the state of that element itself. Fine-
tuning resolves the reference of the target model from its own preset, so a
target that names the condition of an element uses it, one that names none
takes the default condition of the target, and one without a preset at all
runs without the reference.

The scheme leaves a defect worth knowing under a table that names a ground
state. The charge and spin multiplicity describe a frame as a whole, so atoms
pulled apart inside a frame still carry the condition of the frame while their
reference atoms are ground-state atoms, and the difference for each element
and condition is learned rather than exact; the dissociation limit of a
neutral molecule is therefore not pinned to the table. A reference computed
under one condition, which is also the condition of every frame, is pinned
exactly.

With [native spin](dpa4.md#spin) the reference atom carries a spin vector of
one Bohr magneton per unpaired electron of the neutral ground-state atom; a
differently magnetized isolated atom keeps the deviation the network learns
for it. The type names must then be element symbols.

An entry of `preset_out_bias` names the isolated atom its value belongs to.
The charge and spin condition of the atom is given with `charge` and
`multiplicity`, and the magnitude of its spin moment with `spin`, in the units
of the spin input of the model:

```json
{
  "preset_out_bias": {
    "energy": {
      "Fe": {
        "value": -3.4,
        "spin": 3.0
      },
      "H": {
        "value": -13.4,
        "charge": 0,
        "multiplicity": 2
      },
      "O": -1.5
    }
  }
}
```

A native-spin model gives the reference atom of such an element this moment,
so an atom without neighbors that carries it has exactly the preset energy.
The magnitude alone is given, for collinear and non-collinear moments alike,
because the energy of an isolated atom does not depend on the direction of its
moment. An element whose entry names no moment keeps the unpaired-electron
count. A type that is not an element symbol, such as a separate type for a
Hubbard-corrected species, names its moment and its condition.

The reference follows the network parameters at every training step. Freezing
evaluates the vacuum descriptor of every type once and removes the reference
atoms from the exported model: a fitting without frame or atomic parameters
folds the reference into its bias and runs at the speed of a model without the
option, and a fitting with such parameters, whose reference output varies
between atoms, stores the table and evaluates its references from it. The
fused inference operators of the pt_expt backend take a per-type reference
through the bias; a fitting whose reference varies between atoms is served by
the autograd route instead.

`vacuum_ref` is available for DPA4/SeZM on the PyTorch backend and for the
graph-native models (DPA1, DPA2, DPA4 and DPA4C) on the pt_expt backend, whose
flat node axis carries the reference atoms. Fine-tuning keeps the reference
and applies its configured `preset_out_bias` without fitting assigned outputs.
Standalone `dp change-bias` also keeps the reference, but fits residuals from
the stored bias without reapplying checkpoint presets. Non-finite stored bias
cells covered by a finite checkpoint preset are recovered before residual
fitting; finite adjusted values are preserved. To set an energy bias explicitly
without statistics, use `dp change-bias --bias-value ...`.

## Loss

The loss function $L$ for training energy is given by

$$L = p_e L_e + p_f L_f + p_v L_v$$

where $L_e$, $L_f$, and $L_v$ denote the loss in energy, forces and virials, respectively. $p_e$, $p_f$, and $p_v$ give the prefactors of the energy, force and virial losses. The prefectors may not be a constant, rather it changes linearly with the learning rate. Taking the force prefactor for example, at training step $t$, it is given by

$$p_f(t) = p_f^0 \frac{ \alpha(t) }{ \alpha(0) } + p_f^\infty ( 1 - \frac{ \alpha(t) }{ \alpha(0) })$$

where $\alpha(t)$ denotes the learning rate at step $t$. $p_f^0$ and $p_f^\infty$ specifies the $p_f$ at the start of the training and the limit of $t \to \infty$ (set by {ref}`start_pref_f <loss[ener]/start_pref_f>` and {ref}`limit_pref_f <loss[ener]/limit_pref_f>`, respectively), i.e.

```math
pref_f(t) = start_pref_f * ( lr(t) / start_lr ) + limit_pref_f * ( 1 - lr(t) / start_lr )
```

The {ref}`loss <loss>` section in the `input.json` is

```json
    "loss" : {
	"start_pref_e":	0.02,
	"limit_pref_e":	1,
	"start_pref_f":	1000,
	"limit_pref_f":	1,
	"start_pref_v":	0,
	"limit_pref_v":	0,
	"loss_func":	"mse",
	"intensive_ener_virial":	false
    }

```

The options {ref}`start_pref_e <loss[ener]/start_pref_e>`, {ref}`limit_pref_e <loss[ener]/limit_pref_e>`, {ref}`start_pref_f <loss[ener]/start_pref_f>`, {ref}`limit_pref_f <loss[ener]/limit_pref_f>`, {ref}`start_pref_v <loss[ener]/start_pref_v>` and {ref}`limit_pref_v <loss[ener]/limit_pref_v>` determine the start and limit prefactors of energy, force and virial, respectively.

The {ref}`loss_func <loss[ener]/loss_func>` option specifies the type of loss function to use. Two options are available:

- `"mse"` (default): Mean Squared Error (L2 loss). This is the standard loss function that penalizes large errors more heavily.
- `"mae"`: Mean Absolute Error (L1 loss). This loss function is less sensitive to outliers and may be preferred when the training data contains occasional large errors.

When using `loss_func="mse"`, the training will output `rmse_e`, `rmse_f`, `rmse_v` metrics (root mean square errors). When using `loss_func="mae"`, the training will output `mae_e`, `mae_f`, `mae_v` metrics (mean absolute errors).

The {ref}`intensive_ener_virial <loss[ener]/intensive_ener_virial>` option (default is `false`) controls the normalization of the energy and virial loss terms when `loss_func="mse"`. If set to `true`, these terms are normalized by $1/N^2$ (making them "intensive"), ensuring the loss scale remains consistent across different system sizes $N$. If `false`, the legacy $1/N$ normalization is used. This option is highly recommended for multi-task learning.

If one does not want to train with virial, then he/she may set the virial prefactors {ref}`start_pref_v <loss[ener]/start_pref_v>` and {ref}`limit_pref_v <loss[ener]/limit_pref_v>` to 0.

### Vector force errors and Huber loss

On PyTorch, PyTorch Exportable, JAX and TensorFlow 2, setting `f_use_norm` to `true` requires `loss_func="mae"` or `use_huber=true`. It applies the force loss to the Euclidean length of each atom's force error. The default evaluates the three Cartesian errors separately. For example, the following `loss` settings average the vector error lengths:

```json
{
  "type": "ener",
  "loss_func": "mae",
  "f_use_norm": true
}
```

Enable `use_huber` with the default `loss_func="mse"` setting. With `loss_func="mae"`, MAE takes precedence on PyTorch, PyTorch Exportable, JAX and TensorFlow 2. Paddle uses MAE for energy and force, but still uses Huber for an active virial loss. Huber loss is incompatible with `relative_f`, atom-prefactor force loss, generalized force loss and full-matrix Hessian loss. [Hessian-vector products](train-energy-hessian.md#hessian-vector-products) use a separate squared error. `huber_delta` sets the transition threshold. Huber uses per-atom energy and virial residuals. Atomic-energy loss shares the energy threshold. A scalar (default `0.01`) applies to all three terms. A list must contain exactly three thresholds in energy, force, virial order, even if a term has zero weight:

```json
{
  "type": "ener",
  "use_huber": true,
  "huber_delta": [
    0.01,
    0.1,
    0.05
  ]
}
```

### Symmetric virial labels

For symmetric stress or virial labels, set `loss.symm_virial` to `true`.
The loss compares the symmetric parts of both tensors and retains the
nine-component averaging convention. The default is `false`.
This option supports PyTorch Exportable, JAX and TensorFlow 2 energy training.

Training validation, including full validation and EMA validation, uses the
same setting. Learning curves label the comparison as `rmse_symm_v` or
`mae_symm_v`. Full validation uses `SYMM_V` and `SYMM_S` for virial and
stress columns; no additional metric columns are added.
The `validating.validation_metric` input stays `S:MAE`, `S:RMSE`, `V:MAE`
or `V:RMSE`; it inherits `symm_virial` from the loss and needs no prefix.
Model predictions still contain the complete virial. To evaluate a checkpoint
or frozen model with the same convention, use:

```bash
dp test -m model.pt2 -s /path/to/system --symm-virial
```

Changing this setting when resuming full validation is rejected because the
stored best-checkpoint scores use the previous convention. Start a new run
when changing the comparison convention.

### Prefactor force loss with default atom preference

> [!NOTE]
> **Supported backends**: PyTorch-TorchScript {{ pytorch_icon }}, DP {{ dpmodel_icon }}

When using the prefactor force loss (controlled by {ref}`start_pref_pf <loss[ener]/start_pref_pf>` and {ref}`limit_pref_pf <loss[ener]/limit_pref_pf>`), the training data typically requires an `atom_pref.npy` file in each system directory to specify per-atom prefactors $q_k$. If `atom_pref.npy` is not provided, the {ref}`use_default_pf <loss[ener]/use_default_pf>` option can be set to `true` to use a default atom preference of 1.0 for all atoms:

```json
    "loss" : {
        "start_pref_e": 0.02,
        "limit_pref_e": 1,
        "start_pref_f": 1000,
        "limit_pref_f": 1,
        "start_pref_v": 0,
        "limit_pref_v": 0,
        "start_pref_pf": 1.0,
        "limit_pref_pf": 1.0,
        "use_default_pf": true
    }
```

This allows using the prefactor force loss without requiring `atom_pref.npy` files. When `atom_pref.npy` is provided in the training data, it will be used as-is regardless of the `use_default_pf` setting.

Note that `use_default_pf` is only effective for the PyTorch-TorchScript and DP (NumPy reference) backends. The TensorFlow and Paddle backends raise `NotImplementedError` when `use_default_pf` is set to `true`.

[^1]: This section is built upon Jinzhe Zeng, Duo Zhang, Denghui Lu, Pinghui Mo, Zeyu Li, Yixiao Chen, Marián Rynik, Li'ang Huang, Ziyao Li, Shaochen Shi, Yingze Wang, Haotian Ye, Ping Tuo, Jiabin Yang, Ye Ding, Yifan Li, Davide Tisi, Qiyu Zeng, Han Bao, Yu Xia, Jiameng Huang, Koki Muraoka, Yibo Wang, Junhan Chang, Fengbo Yuan, Sigbjørn Løland Bore, Chun Cai, Yinnian Lin, Bo Wang, Jiayan Xu, Jia-Xin Zhu, Chenxing Luo, Yuzhi Zhang, Rhys E. A. Goodall, Wenshuo Liang, Anurag Kumar Singh, Sikai Yao, Jingchao Zhang, Renata Wentzcovitch, Jiequn Han, Jie Liu, Weile Jia, Darrin M. York, Weinan E, Roberto Car, Linfeng Zhang, Han Wang, [J. Chem. Phys. 159, 054801 (2023)](https://doi.org/10.1063/5.0155600) licensed under a [Creative Commons Attribution (CC BY) license](http://creativecommons.org/licenses/by/4.0/).
