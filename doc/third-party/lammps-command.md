# Run MD with LAMMPS

> [!NOTE]
> See [Environment variables](../env.md) for the runtime environment variables.

> [!NOTE]
> Each MPI rank can only use at most one GPU card.
> See [How to control the parallelism of a job](../troubleshooting/howtoset_num_nodes.md) for details.

Leave the pair Newton setting at its default. Omit `newton` from the input
and omit Newton and neighbor-list overrides from `-pk kokkos`. Ordinary
runs use Newton on. GPU Kokkos runs with `-k on g N -sf kk` use Newton off
and a full neighbor list. Overriding pair Newton can give incorrect forces
across MPI domains even when the energy is unchanged.

## CPU placement for a single GPU

On a multi-socket Linux host, use `nvidia-smi topo -m` to find the CPUs nearest the GPU and `taskset -pc $$` to see the shell’s current CPU affinity. Check the scheduler allocation as well, since it may permit fewer CPUs than the affinity mask.
For a single MPI rank, if CPUs 0–25 are near the GPU and allowed by both the scheduler and the current affinity, try `taskset -c 0-25 lmp -in in.lammps`.
Compare the LAMMPS loop time with the default placement using the same input and thread count. Keep any binding required by your scheduler.

## units

The `deepmd` pair style supports physical LAMMPS unit styles, including `metal`, `real`, and `si`. The reduced `lj` units are unsupported. The native-spin pair styles `dpa4spin` and `dpa4spin/kk` require `units metal`.

The most commonly used units are `metal`, since the internal units of distance, energy, force, and charge in DeePMD-kit are `\AA`, `eV`, `eV / \AA`, and `proton charge`, respectively. These units are consistent with the `metal` units in LAMMPS.

For the `deepmd` pair style, LAMMPS converts quantities automatically when using `real` or `si`.

The only thing that one needs to take care is the unit of the output of `compute deeptensor/atom`. Working with `metal` units for `compute deeptensor/atom` is totally fine, since there is no unit conversion. For other unit styles, we currently assume that the output of the `compute deeptensor/atom` command has the unit of distance and have applied the unit conversion factor of distance. If a user wants to infer quantities with units other than distance, the user is encouraged to open a GitHub feature request, so that the unit conversion factor can be added.

## Enable DeePMD-kit plugin (plugin mode)

If you are using the plugin mode, enable DeePMD-kit package in LAMMPS with `plugin` command:

```lammps
plugin load libdeepmd_lmp.so
```

After LAMMPS version `patch_24Mar2022`, another way to load plugins is to set the environmental variable `LAMMPS_PLUGIN_PATH`:

```sh
LAMMPS_PLUGIN_PATH=$deepmd_root/lib/deepmd_lmp
```

where `$deepmd_root` is the directory to [install C++ interface](../install/install-from-source.md).

The built-in mode doesn't need this step.

## pair_style `deepmd`

The DeePMD-kit package provides the pair_style `deepmd`, the standard potential energy model. For an example LAMMPS input one may check [the example input file for pair_style `deepmd`](../../examples/water/lmp/in.lammps). To use a `deepspin` model one is referred to [pair_style `deepspin`](#pair_style-deepspin).

```lammps
pair_style deepmd models ... keyword value ...
```

- deepmd = style of this pair_style
- models = frozen model(s) to compute the interaction.
  If multiple models are provided, then only the first model serves to provide energy and force prediction for each timestep of molecular dynamics,
  and the model deviation will be computed among all models every `out_freq` timesteps.
- keyword = _out_file_ or _out_freq_ or _fparam_ or _fparam_from_compute_ or _fparam_from_fix_ or _aparam_from_compute_ or _charge_spin_ or _atomic_ or _relative_ or _relative_v_ or _aparam_ or _ttm_ or _center_group_ or _environment_cutoff_ or _include_molecule_

<pre>
    <i>out_file</i> value = filename
        filename = The file name for the model deviation output. Default is model_devi.out
    <i>out_freq</i> value = freq
        freq = Frequency for the model deviation output. Default is 100.
    <i>fparam</i> value = parameters
        parameters = one or more frame parameters required for model evaluation.
    <i>fparam_from_compute</i> value = id
        id = compute id used to update the frame parameter.
    <i>fparam_from_fix</i> value = id [index]
        id = fix ID used to update the frame parameter.
        index = optional 1-based starting index for a global fix vector.
    <i>aparam_from_compute</i> value = id
        id = compute id used to update the atom parameter.
    <i>charge_spin</i> value = parameters
        parameters = the per-frame charge/spin values (dim_chg_spin numbers) required by models trained with a charge/spin embedding (e.g. DPA-3 with add_chg_spin_ebd). If omitted, the model's stored default_chg_spin is used.
    <i>atomic</i> = no value is required.
        If this keyword is set, the force model deviation of each atom will be output.
    <i>relative</i> value = level
        level = The level parameter for computing the relative model deviation of the force
    <i>relative_v</i> value = level
        level = The level parameter for computing the relative model deviation of the virial
    <i>aparam</i> value = parameters
        parameters = one or more atomic parameters of each atom required for model evaluation
    <i>ttm</i> value = id
        id = fix ID of fix ttm
    <i>center_group</i> value = group-ID
        group-ID = atoms that are always included and define the centers of compact subsystem selection
    <i>environment_cutoff</i> value = distance
        distance = cutoff around center_group atoms, in the current LAMMPS distance units
    <i>include_molecule</i> value = yes or no
        yes = include every DeePMD-mapped atom with the same positive molecule ID as an atom inside environment_cutoff (default)
        no = include only individual atoms inside environment_cutoff
</pre>

### Examples

```lammps
pair_style deepmd graph.pb
pair_style deepmd graph.pb fparam 1.2
pair_style deepmd graph_0.pb graph_1.pb graph_2.pb out_file md.out out_freq 10 atomic relative 1.0
pair_style deepmd graph_0.pb graph_1.pth out_file md.out out_freq 100
pair_coeff * * O H

pair_style deepmd cp.pb fparam_from_compute TEMP
compute    TEMP all temp

pair_style deepmd ener.pb aparam_from_compute 1
compute    1 all ke/atom

pair_style deepmd dpa3.pth charge_spin 1.0 2.0

group qm id 1:16
pair_style deepmd dprc.pb center_group qm environment_cutoff 6.0 include_molecule yes
```

### Description

Evaluate the interaction of the system by using [Deep Potential][dp] or [Deep Potential Smooth Edition][dp-se]. It is noticed that deep potential is not a "pairwise" interaction, but a multi-body interaction.

This pair style takes the deep potential defined in a model file that usually has .pb/.pth/.savedmodel extensions. The model can be trained and frozen from multiple backends by package [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit), which can have either double or single float precision interface.

The model deviation evaluates the consistency of the force predictions from multiple models. By default, only the maximal, minimal and average model deviations are output. If the key `atomic` is set, then the model deviation of force prediction of each atom will be output.
The unit follows [LAMMPS units](#units) and the [scale factor](https://docs.lammps.org/pair_hybrid.html) is not applied.
Every element selected by `pair_coeff` must have the same index in every
model's type map. Elements not selected by the simulation may differ.
On CUDA, `deepmd/kk` and `dpa4spin/kk` load their models on the device selected by Kokkos. These Kokkos pair styles require a CUDA execution space.

The Kokkos variant `deepmd/kk` computes the model deviation in the same way, for models of one cutoff frozen alike: either every model carries the compact canonical lower, which a compressed DPA4C model and a single-precision DPA4 model frozen with `dp --pt-expt freeze` on a CUDA device carry, or none does and all are frozen in the same precision; and either every model carries a long-range module or none does.

By default, the model deviation is output in absolute value. If the keyword `relative` is set, then the relative model deviation of the force will be output, including values output by the keyword `atomic`. The relative model deviation of the force on atom $i$ is defined by

$$E_{f_i}=\frac{\left|D_{f_i}\right|}{\left|f_i\right|+l}$$

where $D_{f_i}$ is the absolute model deviation of the force on atom $i$, $f_i$ is the norm of the force and $l$ is provided as the parameter of the keyword `relative`.
If the keyword `relative_v` is set, then the relative model deviation of the virial will be output instead of the absolute value, with the same definition of that of the force:

$$E_{v_i}=\frac{\left|D_{v_i}\right|}{\left|v_i\right|+l}$$

If the keyword `fparam` is set, the given frame parameter(s) will be fed to the model.
If the keyword `fparam_from_compute` is set, the global parameter(s) from compute command (e.g., temperature from [compute temp command](https://docs.lammps.org/compute_temp.html)) will be fed to the model as the frame parameter(s).
If the keyword `fparam_from_fix` is set, the global parameter(s) from fix command will be fed to the model as the frame parameter(s). This is intended for generalized coordinates that are naturally carried by a fix, for example the potentiostat variable in `fix uvt`. See [compute `deepmd/fparam/dedn`](#compute-deepmdfparamdedn) for evaluating the corresponding energy derivative.
If the keyword `aparam_from_compute` is set, the atomic parameter(s) from compute command (e.g., per-atom translational kinetic energy from [compute ke/atom command](https://docs.lammps.org/compute_ke_atom.html)) will be fed to the model as the atom parameter(s).
If the keyword `aparam` is set, the given atomic parameter(s) will be fed to the model, where each atom is assumed to have the same atomic parameter(s).
If the keyword `charge_spin` is set, the given per-frame charge/spin value(s) will be fed to models that were trained with a charge/spin embedding (e.g. DPA-3 with `add_chg_spin_ebd`). If the keyword is not set, the model's stored `default_chg_spin` (if any) is used.
If the keyword `ttm` is set, electronic temperatures from [fix ttm command](https://docs.lammps.org/fix_ttm.html) will be fed to the model as the atomic parameters.

If `center_group` and `environment_cutoff` are set, `pair_style deepmd` evaluates the model on a dynamically selected compact subsystem. Every atom in `center_group` is included. Every other model atom within `environment_cutoff` of a center atom is included using periodic minimum-image distances; orthogonal and restricted triclinic cells are supported. With the default `include_molecule yes`, a cutoff hit promotes every DeePMD-mapped atom with the same positive LAMMPS molecule ID, so a solvent molecule represented by the model is not truncated. With `include_molecule no`, only the individual atom is selected.

Atoms outside the compact subsystem are removed before the model backend is called. Their DeePMD force, atomic energy, atomic virial, and atomic model-deviation output are zero. Energy and global virial are accumulated from the compact subsystem normally. When multiple models are supplied, every model receives the same selection, and the force and virial deviation summaries are normalized by the number of selected model atoms rather than the full LAMMPS atom count.

Compact evaluation is intended to be physically equivalent to full-system evaluation when atoms outside `environment_cutoff` have no contribution to the model. The user must choose an environment cutoff that covers the relevant model interaction range and ensure that excluded atom-type energy biases are zero where required by the model construction. For whole-molecule selection, every environment atom that can enter the cutoff must have a positive molecule ID. The center group must contain only atom types mapped to the model, not `NULL` types.

Only a single `pair_coeff` command is used with the deepmd style which specifies atom names. These are mapped to LAMMPS atom types (integers from 1 to Ntypes) by specifying Ntypes additional arguments after `* *` in the `pair_coeff` command.
If atom names are not set in the `pair_coeff` command, the training parameter {ref}`type_map <model/type_map>` will be used by default.
If a mapping value is specified as `NULL`, the mapping is not performed. This can be used when a deepmd potential is used as part of the hybrid pair style. The `NULL` values are placeholders for atom types that will be used with other potentials.
If the training parameter {ref}`type_map <model/type_map>` is not set, atom names in the `pair_coeff` command cannot be set. In this case, atom type indexes in [`type.raw`](../data/system.md) (integers from 0 to Ntypes-1) will map to LAMMPS atom types.

### Restrictions

- The `deepmd` pair style is provided in the USER-DEEPMD package, which is compiled from the DeePMD-kit, visit the [DeePMD-kit website](https://github.com/deepmodeling/deepmd-kit) for more information.
- Compact `center_group` evaluation is currently supported by `pair_style deepmd`; `pair_style deepmd/kk` diagnoses this mode as unsupported.
- Compact `center_group` evaluation does not support models with a long-range module, `fix dplr`, `neigh_modify exclude`/`include`, or `pair_style hybrid` configurations that skip pairs between model-mapped atom types.

## pair_style `deepspin`

The DeePMD-kit package provides the pair_style `deepspin`, which is specifically designed for simulations within systems that include spin.
For further details, please refer to the examples [`deepspin`](../../examples/spin/lmp/in.force).

```lammps
pair_style deepspin models ... keyword value ...
```

- deepspin = style of this pair_style
- models = frozen model(s) to compute the interaction.
  If multiple models are provided, then only the first model serves to provide energy, force and magnetic force prediction for each timestep of molecular dynamics,
  and the model deviation will be computed among all models every `out_freq` timesteps.
- keyword = _out_file_ or _out_freq_ or _fparam_ or _fparam_from_compute_ or _aparam_from_compute_ or _charge_spin_ or _atomic_ or _relative_ or _aparam_ or _ttm_

> [!NOTE]
> Please note that the `deepspin` pair style does not provide the six-component per-atom virial of `compute stress/atom`; use `compute centroid/stress/atom` for the nine-component per-atom virial.

<pre>
    <i>out_file</i> value = filename
        filename = The file name for the model deviation output. Default is model_devi.out
    <i>out_freq</i> value = freq
        freq = Frequency for the model deviation output. Default is 100.
    <i>fparam</i> value = parameters
        parameters = one or more frame parameters required for model evaluation.
    <i>fparam_from_compute</i> value = id
        id = compute id used to update the frame parameter.
    <i>aparam_from_compute</i> value = id
        id = compute id used to update the atom parameter.
    <i>charge_spin</i> value = parameters
        parameters = one or more charge/spin condition values required by models trained with a charge/spin embedding.
    <i>atomic</i> = no value is required.
        If this keyword is set, the force and magnetic force model deviation of each atom will be output.
    <i>relative</i> value = level
        level = The level parameter for computing the relative model deviation of the force and magnetic force
    <i>aparam</i> value = parameters
        parameters = one or more atomic parameters of each atom required for model evaluation
    <i>ttm</i> value = id
        id = fix ID of fix ttm
</pre>

### Examples

```lammps
pair_style deepspin graph.pb
pair_style deepspin graph.pb fparam 1.2
pair_style deepspin graph_0.pb graph_1.pb graph_2.pb out_file md.out out_freq 10 atomic relative 1.0
pair_style deepspin graph_0.pb graph_1.pth out_file md.out out_freq 100
pair_coeff * * Ni O

pair_style deepspin cp.pb fparam_from_compute TEMP
compute    TEMP all temp

pair_style deepspin spin.pb aparam_from_compute 1
compute    1 all ke/atom

pair_style deepspin dpa4_spin.pt2 charge_spin 1.0 2.0
```

### Description

Evaluate the interaction of the system with spin by using [DeepSPIN][dpspin] models. It is noticed that deep spin model is not a "pairwise" interaction, but a multi-body interaction.

This pair style takes the deep spin model defined in a model file that usually has .pb/.pth/.savedmodel extensions. The model can be trained and frozen from multiple backends by package [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit), which can have either double or single float precision interface.

If the keyword `charge_spin` is set, the given per-frame charge/spin value(s) will be fed to models that were trained with a charge/spin embedding. If the keyword is not set, the model's stored `default_chg_spin` (if any) is used. When multiple models are given, the same `charge_spin` is fed to every model.

The model deviation evaluates the consistency of the force and magnetic force predictions from multiple models. By default, only the maximal, minimal and average model deviations are output. If the key `atomic` is set, then the model deviation of force and magnetic force prediction of each atom will be output.
The unit follows [LAMMPS units](#units) and the [scale factor](https://docs.lammps.org/pair_hybrid.html) is not applied.

Other settings and output for this pair style is the same as `deepmd` pair style, please see the detailed description [above](#pair_style-deepmd).

> [!NOTE]
> Please note that the `deepspin` pair style does not provide the six-component per-atom virial of `compute stress/atom`; use `compute centroid/stress/atom` for the nine-component per-atom virial.

### Restrictions

- The `deepspin` pair style is provided in the USER-DEEPMD package, which is compiled from the DeePMD-kit, visit the [DeePMD-kit website](https://github.com/deepmodeling/deepmd-kit) for more information.

## pair_style `dpa4spin`

The DeePMD-kit package provides the pair_style `dpa4spin` for native-spin [DPA4](../model/dpa4.md) and [DPA4C](../model/dpa4c.md) models, which take the magnetic moment of each atom as an input and create no virtual atoms. The Kokkos variant `dpa4spin/kk` keeps the graph and the moments in device memory. For an example LAMMPS input one may check [the example input file for pair_style `dpa4spin`](../../examples/spin/dpa4c/lmp/in.lammps).

```lammps
pair_style dpa4spin models ... keyword value ...
```

- dpa4spin = style of this pair_style
- models = frozen native-spin model(s) to compute the interaction.
  If multiple models are provided, then only the first model serves to provide energy, force and magnetic force prediction for each timestep of molecular dynamics,
  and the model deviation will be computed among all models every `out_freq` timesteps.
- keyword = _charge_spin_ or _out_file_ or _out_freq_ or _atomic_ or _relative_ or _relative_v_

<pre>
    <i>charge_spin</i> value = parameters
        parameters = the dim_chg_spin charge/spin values that a model trained with a charge/spin embedding takes for the whole run. If omitted, the model's stored default_chg_spin is used.
    <i>out_file</i> value = filename
        filename = The file name for the model deviation output. Default is model_devi.out
    <i>out_freq</i> value = freq
        freq = Frequency for the model deviation output. Default is 100.
    <i>atomic</i> = no value is required.
        If this keyword is set, the force model deviation of each atom will be output.
    <i>relative</i> value = level
        level = The level parameter for computing the relative model deviation of the force and magnetic force
    <i>relative_v</i> value = level
        level = The level parameter for computing the relative model deviation of the virial
</pre>

### Examples

```lammps
atom_style spin
atom_modify map yes
pair_style dpa4spin frozen_model.pt2
pair_coeff * * Ni O

pair_style dpa4spin frozen_model.pt2 charge_spin 1.0 2.0
pair_style dpa4spin/kk compressed_model.pt2
pair_style dpa4spin model_0.pt2 model_1.pt2 model_2.pt2 out_file md.out out_freq 10 atomic
```

### Description

Evaluate the interaction of a system with magnetic moments by a native-spin DPA4 or DPA4C model, which returns the energy, the force and the magnetic force of every atom. The pair style computes the global virial and, through `compute centroid/stress/atom`, the nine-component per-atom virial; `compute stress/atom` stops with an error, because the pair style provides no six-component per-atom virial.

The pair style stores the magnetic force in the convention of the LAMMPS SPIN package, as [pair_style `deepspin`](#pair_style-deepspin) does: the negative energy gradient `-dE/dS` with respect to the moment, all three components of it, scaled by the moment magnitude over `hbar`. The TSPIN fixes of the SPIN package, `fix nve/tspin` and its thermostats, integrate the direction and the magnitude of every moment from this force.

The model deviation of the force and the magnetic force is written as by [pair_style `deepspin`](#pair_style-deepspin), with the same columns, and the magnetic force enters it as the negative energy gradient `-dE/dS` that the models return. Selected elements must have the same indices in all models. With `dpa4spin/kk`, the cutoffs must also agree; the same `charge_spin` is fed to every model.

### Restrictions

- The `dpa4spin` pair style requires `units metal`, `atom_style spin`, and on a single MPI rank an atom map (`atom_modify map yes`).
- The `dpa4spin` pair style passes no frame or atomic parameters, so a native-spin model with atomic parameters, or with frame parameters that have no default, runs with [pair_style `deepspin`](#pair_style-deepspin), as does a spin model of the virtual-atom scheme.
- `dpa4spin/kk` requires archives of the compact canonical lower, which a compressed DPA4C model and a single-precision DPA4 model frozen with `dp --pt-expt freeze` on a CUDA device carry, for every model of an ensemble, and LAMMPS 4 Jul 2026 or newer with the KOKKOS package on the GPU backend. Earlier releases can corrupt ghost spin-field communication and migrated atom velocities.
- In [plugin mode](../install/install-lammps.md#install-lammps-plugin-mode), `dpa4spin/kk` requires a DeePMD-kit plugin built with `DEEPMD_LAMMPS_KOKKOS=ON`.
- The `fix nve/spin` of a stock LAMMPS build does not use the magnetic force of this pair style: the fix evaluates the magnetic force itself, through the pair styles whose names begin with `spin`. With no such pair style, the fix runs silently on a single MPI rank and stops with a sectoring error on several. Spin dynamics with this pair style uses the TSPIN fixes, which LAMMPS provides in its releases after 30 Sep 2026.
- The `dpa4spin` pair style is provided in the USER-DEEPMD package, which is compiled from the DeePMD-kit, visit the [DeePMD-kit website](https://github.com/deepmodeling/deepmd-kit) for more information.

## compute `deepmd/fparam/dedn`

The `deepmd/fparam/dedn` compute evaluates a finite-difference derivative of the model energy with respect to a chosen frame parameter source.

```lammps
compute ID group-ID deepmd/fparam/dedn source [delta]
```

- `source` can be a global variable (`v_name`), a compute (`c_ID`) or a fix (`f_ID`).
- `source[index]` may be used for vector-valued computes or fixes, with 1-based indexing.
- `delta` is the perturbation used in the central difference formula. If omitted, a small default perturbation is used.
- The compute performs two additional model-energy evaluations, at `source + delta`
  and `source - delta`. It does not consume a direct derivative tensor from the model.
- This path currently requires `pair_style deepmd` with one model and one frame-parameter
  dimension. It therefore works with existing supported backends and models that accept
  a scalar frame parameter; no `o_dE_dN` or other derivative output is required.

## Compute tensorial properties

The DeePMD-kit package provides the compute `deeptensor/atom` for computing atomic tensorial properties.

```lammps
compute ID group-ID deeptensor/atom model_file
```

- ID: user-assigned name of the computation
- group-ID: ID of the group of atoms to compute
- deeptensor/atom: the style of this compute
- model_file: the name of the binary model file.

At this time, the training parameter {ref}`type_map <model/type_map>` will be mapped to LAMMPS atom types.

### Examples

```lammps
compute         dipole all deeptensor/atom dipole.pb
```

The result of the compute can be dumped to trajectory file by

```lammps
dump            1 all custom 100 water.dump id type c_dipole[1] c_dipole[2] c_dipole[3]
```

### Restrictions

- The `deeptensor/atom` compute is provided in the USER-DEEPMD package, which is compiled from the DeePMD-kit, visit the [DeePMD-kit website](https://github.com/deepmodeling/deepmd-kit) for more information.
- For the issue of using a unit style for `compute deeptensor/atom`, refer to the discussions in [units](#units) of this page.

## Combine with other commands

### Long-range interaction

The reciprocal space part of the long-range interaction can be calculated by LAMMPS command `kspace_style`. To use it with DeePMD-kit, one writes

```lammps
pair_style	deepmd graph.pb
pair_coeff  * *
kspace_style	pppm 1.0e-5
kspace_modify	gewald 0.45
```

Please notice that the DeePMD does nothing to the direct space part of the electrostatic interaction, because this part is assumed to be fitted in the DeePMD model (the direct space cut-off is thus the cut-off of the DeePMD model). The splitting parameter `gewald` is modified by the `kspace_modify` command.

### Use of the centroid/stress/atom to get the full 3x3 "atomic-virial"

The [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit) also allows the computation of per-atom stress tensor defined as:

$$dvatom=-\sum_{m}( \mathbf{r}_n- \mathbf{r}_m) \frac{de_m}{d\mathbf{r}_n}$$

Where $\mathbf{r}_n$ is the atomic position of nth atom, $\mathbf{v}_n$ velocity of the atom and $\frac{de_m}{d\mathbf{r}_n}$ the derivative of the atomic energy.

In LAMMPS one can get the per-atom stress using the command `centroid/stress/atom`:

```lammps
compute ID group-ID centroid/stress/atom NULL virial
```

see [LAMMPS doc page](https://docs.lammps.org/compute_stress_atom.html#thompson2) for more details on the meaning of the keywords.

:::{versionchanged} v2.2.3
v2.2.2 or previous versions passed per-atom stress (`cvatom`) with the per-atom pressure tensor, which is inconsistent with [LAMMPS's definition](https://docs.lammps.org/compute_stress_atom.html). LAMMPS defines per-atom stress as the negative of the per-atom pressure tensor. Such behavior is corrected in v2.2.3.
:::

#### Examples

In order of computing the 9-component per-atom stress

```lammps
compute stress all centroid/stress/atom NULL virial
```

Thus `c_stress` is an array with 9 components in the order `xx,yy,zz,xy,xz,yz,yx,zx,zy`.

If you use this feature please cite [D. Tisi, L. Zhang, R. Bertossa, H. Wang, R. Car, S. Baroni - arXiv preprint arXiv:2108.10850, 2021](https://arxiv.org/abs/2108.10850)

### Computation of heat flux

Using a per-atom stress tensor one can, for example, compute the heat flux defined as:

$$\mathbf J = \sum_n e_n \mathbf v_n + \sum_{n,m} ( \mathbf r_m- \mathbf r_n) \frac{de_m}{d\mathbf r_n} \mathbf v_n$$

to compute the heat flux with LAMMPS:

```lammps
compute ke_ID all ke/atom
compute pe_ID all pe/atom
compute stress_ID group-ID centroid/stress/atom NULL virial
compute flux_ID all heat/flux ke_ID pe_ID stress_ID
```

#### Examples

```lammps
compute ke all ke/atom
compute pe all pe/atom
compute stress all centroid/stress/atom NULL virial
compute flux all heat/flux ke pe stress
```

`c_flux` is a global vector of length 6. The first three components are the $x$, $y$ and $z$ components of the full heat flux vector. The others are the components of the so-called convective portion, see [LAMMPS doc page](https://docs.lammps.org/compute_heat_flux.html) for more detailes.

If you use these features please cite [D. Tisi, L. Zhang, R. Bertossa, H. Wang, R. Car, S. Baroni - arXiv preprint arXiv:2108.10850, 2021](https://arxiv.org/abs/2108.10850)

### D3 dispersion

> [!NOTE]
> Requires LAMMPS version 4Feb2025 or newer.

The DP model can be trained using plain DFT calculations without the dispersion correction, and the dispersion correction can be added during the simulation via the [`pair_style dispersion/d3` command](https://docs.lammps.org/pair_dispersion_d3.html#pair-style-dispersion-d3-command).
For example, when `water.pb` is trained against the PBE0 functional, the simulation can be performed under the PBE0-D3 level with the following commands:

```lammps
pair_style hybrid/overlay deepmd water.pb dispersion/d3 original pbe0 30.0 20.0
pair_coeff * * deepmd O H
pair_coeff * * dispersion/d3 O H
```

[dp]: https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.143001
[dp-se]: https://dl.acm.org/doi/10.5555/3327345.3327356
[dpspin]: https://doi.org/10.1103/PhysRevB.110.064427
