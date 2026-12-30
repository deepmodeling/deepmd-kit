# Run MD with LAMMPS

> [!NOTE]
> See [Environment variables](../env.md) for the runtime environment variables.

> [!NOTE]
> Each MPI rank can only use at most one GPU card.
> See [How to control the parallelism of a job](../troubleshooting/howtoset_num_nodes.md) for details.

[Freeze each model](../freeze/freeze.md) to a `.pt2` file on the device
type used for inference. For a multi-rank run, leave `--single-rank` off.
Choose `deepmd` for an ordinary energy model, `deepspin` for a virtual-atom
spin model, or `dpa4spin` for a native-spin model.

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

[`compute deeptensor/atom`](#compute-deeptensoratom) multiplies every
dipole and polarizability component by the length of one ångström in
LAMMPS units. This factor is 1 for `metal` and `real` and `1e-10` for `si`.
For quantities such as a polarizability in Å³, divide the output by this
factor to recover the training units before converting to the desired units.

## Enable DeePMD-kit plugin (plugin mode)

For the [SDK plugin](../install/install-lammps.md#install-lammps-plugin-mode),
load the library in the LAMMPS input before setting the pair style.
Specify the full path if the library is outside the loader's search path.

```lammps
plugin load libdeepmd_lmp.so
```

With LAMMPS `patch_24Mar2022` or later, you can also set
`LAMMPS_PLUGIN_PATH` before starting LAMMPS. Here `$deepmd_root` is the
[SDK installation prefix](../install/install-from-source.md).

```sh
export LAMMPS_PLUGIN_PATH="$deepmd_root/lib/deepmd_lmp"
```

The built-in mode loads DeePMD-kit automatically.

## pair_style `deepmd`

The DeePMD-kit package provides the pair_style `deepmd`, the standard potential energy model. For an example LAMMPS input one may check [the example input file for pair_style `deepmd`](../../examples/water/lmp/in.lammps). To use a `deepspin` model one is referred to [pair_style `deepspin`](#pair_style-deepspin).

```lammps
pair_style deepmd models ... keyword value ...
```

- deepmd = style of this pair_style
- models = frozen model(s) to compute the interaction.
  If multiple models are provided, then only the first model serves to provide energy and force prediction for each timestep of molecular dynamics,
  and the model deviation will be computed among all models every `out_freq` timesteps.
- keyword = _out_file_ or _out_freq_ or _fparam_ or _fparam_from_compute_ or _fparam_from_fix_ or _aparam_from_compute_ or _charge_spin_ or _atomic_ or _relative_ or _relative_v_ or _aparam_ or _ttm_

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
</pre>

### Examples

```lammps
pair_style deepmd model.pt2
pair_style deepmd model.pt2 fparam 1.2
pair_style deepmd model_0.pt2 model_1.pt2 model_2.pt2 out_file md.out out_freq 10 atomic relative 1.0
pair_style deepmd model_0.pt2 model_1.pt2 out_file md.out out_freq 100
pair_coeff * * O H

pair_style deepmd cp.pt2 fparam_from_compute TEMP
compute    TEMP all temp

pair_style deepmd ener.pt2 aparam_from_compute 1
compute    1 all ke/atom

pair_style deepmd dpa3.pt2 charge_spin 1.0 2.0
```

### Description

The `deepmd` pair style evaluates the many-body interaction defined by a [Deep Potential][dp] or [Deep Potential Smooth Edition][dp-se] model.

The model deviation evaluates the consistency of the force predictions from multiple models. By default, only the maximal, minimal and average model deviations are output. If the key `atomic` is set, then the model deviation of force prediction of each atom will be output.
The unit follows [LAMMPS units](#units) and the [scale factor](https://docs.lammps.org/pair_hybrid.html) is not applied.
Every element selected by `pair_coeff` must have the same index in every
model's type map. Elements not selected by the simulation may differ.
On CUDA, `deepmd/kk` and `dpa4spin/kk` load their models on the device selected by Kokkos. These Kokkos pair styles require a CUDA execution space.

For `deepmd/kk`, freeze a model with a full neighborhood to `.pt2` on CUDA and set `atom_modify map yes` before reading the system. Use `deepmd` for models that limit the neighbor count.

For model deviation with `deepmd/kk`, freeze every model on CUDA with the same cutoff, graph format and edge-vector precision. Use either models that all include a long-range module or models that all omit it.

By default, the model deviation is output in absolute value. If the keyword `relative` is set, then the relative model deviation of the force will be output, including values output by the keyword `atomic`. The relative model deviation of the force on atom $i$ is defined by

$$E_{f_i}=\frac{\left|D_{f_i}\right|}{\left|f_i\right|+l}$$

where $D_{f_i}$ is the absolute model deviation of the force on atom $i$, $f_i$ is the norm of the force and $l$ is provided as the parameter of the keyword `relative`.
If the keyword `relative_v` is set, then the relative model deviation of the virial will be output instead of the absolute value, with the same definition of that of the force:

$$E_{v_i}=\frac{\left|D_{v_i}\right|}{\left|v_i\right|+l}$$

If the keyword `fparam` is set, the given frame parameter(s) will be fed to the model.
If the keyword `fparam_from_compute` is set, the global parameter(s) from compute command (e.g., temperature from [compute temp command](https://docs.lammps.org/compute_temp.html)) will be fed to the model as the frame parameter(s).
During `minimize`, `fparam_from_compute` and `aparam_from_compute` are unsupported: line-search trials can change coordinates repeatedly within one timestep. Use literal `fparam` and `aparam` for known constants.
If the keyword `fparam_from_fix` is set, the global parameter(s) from fix command will be fed to the model as the frame parameter(s). This is intended for generalized coordinates that are naturally carried by a fix, for example the potentiostat variable in `fix uvt`. See [compute `deepmd/fparam/dedn`](#compute-deepmdfparamdedn) for evaluating the corresponding energy derivative.
If the keyword `aparam_from_compute` is set, the atomic parameter(s) from compute command (e.g., per-atom translational kinetic energy from [compute ke/atom command](https://docs.lammps.org/compute_ke_atom.html)) will be fed to the model as the atom parameter(s).
If the keyword `aparam` is set, the given atomic parameter(s) will be fed to the model, where each atom is assumed to have the same atomic parameter(s).
If the keyword `charge_spin` is set, the given per-frame charge/spin value(s) will be fed to models that were trained with a charge/spin embedding (e.g. DPA-3 with `add_chg_spin_ebd`). If the keyword is not set, the model's stored `default_chg_spin` (if any) is used.
If the keyword `ttm` is set, electronic temperatures from [fix ttm command](https://docs.lammps.org/fix_ttm.html) will be fed to the model as the atomic parameters.

Only a single `pair_coeff` command is used with the deepmd style which specifies atom names. These are mapped to LAMMPS atom types (integers from 1 to Ntypes) by specifying Ntypes additional arguments after `* *` in the `pair_coeff` command.
If atom names are not set in the `pair_coeff` command, the training parameter {ref}`type_map <model/type_map>` will be used by default.
If a mapping value is specified as `NULL`, the mapping is not performed. This can be used when a deepmd potential is used as part of the hybrid pair style. The `NULL` values are placeholders for atom types that will be used with other potentials.
If the training parameter {ref}`type_map <model/type_map>` is not set, atom names in the `pair_coeff` command cannot be set. In this case, atom type indexes in [`type.raw`](../data/system.md) (integers from 0 to Ntypes-1) will map to LAMMPS atom types.

### Restrictions

- The `deepmd` pair style is provided in the USER-DEEPMD package, which is compiled from the DeePMD-kit, visit the [DeePMD-kit website](https://github.com/deepmodeling/deepmd-kit) for more information.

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
pair_style deepspin model.pt2
pair_style deepspin model.pt2 fparam 1.2
pair_style deepspin model_0.pt2 model_1.pt2 model_2.pt2 out_file md.out out_freq 10 atomic relative 1.0
pair_style deepspin model_0.pt2 model_1.pt2 out_file md.out out_freq 100
pair_coeff * * Ni O

pair_style deepspin cp.pt2 fparam_from_compute TEMP
compute    TEMP all temp

pair_style deepspin spin.pt2 aparam_from_compute 1
compute    1 all ke/atom

pair_style deepspin spin.pt2 charge_spin 1.0 2.0
```

### Description

Use a frozen [DeepSPIN][dpspin] model that represents spins with virtual atoms. For models with native magnetic moments, use [pair_style `dpa4spin`](#pair_style-dpa4spin).

If the keyword `charge_spin` is set, the given per-frame charge/spin value(s) will be fed to models that were trained with a charge/spin embedding. If the keyword is not set, the model's stored `default_chg_spin` (if any) is used. When multiple models are given, the same `charge_spin` is fed to every model.

The model deviation evaluates the consistency of the force and magnetic force predictions from multiple models. By default, only the maximal, minimal and average model deviations are output. If the key `atomic` is set, then the model deviation of force and magnetic force prediction of each atom will be output.
The unit follows [LAMMPS units](#units) and the [scale factor](https://docs.lammps.org/pair_hybrid.html) is not applied.

Other settings and output for this pair style is the same as `deepmd` pair style, please see the detailed description [above](#pair_style-deepmd).

> [!NOTE]
> Please note that the `deepspin` pair style does not provide the six-component per-atom virial of `compute stress/atom`; use `compute centroid/stress/atom` for the nine-component per-atom virial.

### Restrictions

- The `deepspin` pair style is provided in the USER-DEEPMD package, which is compiled from the DeePMD-kit, visit the [DeePMD-kit website](https://github.com/deepmodeling/deepmd-kit) for more information.
- For virtual-spin `.pt2` models, use `run ... pre yes` to recompute the neighbor cutoff if larger spin magnitudes increase the maximum virtual-atom displacement beyond its initial value.

## pair_style `dpa4spin`

The DeePMD-kit package provides the pair_style `dpa4spin` for native-spin [DPA4](../model/dpa4.md) and [DPA4C](../model/dpa4c.md) models, which take the magnetic moment of each atom as an input and create no virtual atoms. The Kokkos variant `dpa4spin/kk` keeps the graph and the moments in device memory. For an example LAMMPS input one may check [the example input file for pair_style `dpa4spin`](../../examples/spin/dpa4c/lmp/in.lammps).

```lammps
pair_style dpa4spin models ... keyword value ...
```

- dpa4spin = style of this pair_style
- models = frozen native-spin model(s) to compute the interaction.
  If multiple models are provided, then only the first model serves to provide energy, force and magnetic force prediction for each timestep of molecular dynamics,
  and the model deviation will be computed among all models every `out_freq` timesteps.
- Only host `dpa4spin` accepts `fparam`, `aparam` and their compute or fix forms. Both styles accept _charge_spin_ or _out_file_ or _out_freq_ or _atomic_ or _relative_ or _relative_v_

<pre>
    <i>fparam</i> values or <i>aparam</i> values
        Supply the model's frame parameters or the same atomic parameters for every atom.
    <i>fparam_from_compute</i> ID or <i>aparam_from_compute</i> ID
        Read parameters from a compute.
    <i>fparam_from_fix</i> ID [index] or <i>aparam_from_fix</i> ID
        Read parameters from a fix. The optional frame index is one-based.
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
- For virtual-atom spin models, use [pair_style `deepspin`](#pair_style-deepspin).
- Use one source per frame or atomic parameter. Fix values must be available when pair forces are evaluated. An atomic fix must supply per-atom values every force step. A fix updated at the end of a step supplies its last stored value.
- For compute-backed parameters during minimization, see the [`deepmd` minimization restriction](#pair_style-deepmd).
- For `dpa4spin/kk`, freeze every model on CUDA with `dp freeze`. Use a single-precision DPA4 model without frame or atomic parameters, or a compressed DPA4C model. Each archive must use the compact canonical graph format.
- Use LAMMPS 4 Jul 2026 or newer with the KOKKOS CUDA backend for `dpa4spin/kk`. Earlier releases can corrupt ghost spin-field communication and migrated atom velocities.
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
  dimension. The model only needs to accept that scalar frame parameter.

## compute `deeptensor/atom`

Use a frozen [dipole or polarizability model](../model/train-fitting-tensor.md)
to compute per-atom tensors without changing the forces. Choose a model
without spin, frame parameters or atomic parameters.

```lammps
compute ID group-ID deeptensor/atom model.pt2
```

Number LAMMPS atom types in the order of the tensor model's `type_map`.
For example, `["O", "H"]` requires type 1 for oxygen and type 2 for hydrogen.
The compute ignores element names in `pair_coeff`.

To evaluate a single frame after reading the system, use `pair_style zero`
with the tensor model's cutoff. The
[water dipole example](../../examples/water_tensor/dipole/dipole_input.json)
uses a cutoff of 4 Å. With `units metal`, run

```lammps
pair_style zero 4.0
pair_coeff * *
compute dipole all deeptensor/atom dipole.pt2
dump moments all custom 100 water.dump id type c_dipole[1] c_dipole[2] c_dipole[3]
run 0
```

The per-atom array has three columns (`x y z`) for a dipole or nine
(`xx xy xz yx yy yz zx zy zz`) for a polarizability. Atoms outside the
group still contribute as neighbors. Their rows and the rows of atom types
excluded by the model are zero. See [units](#units) for output scaling.

During MD, keep the pair style that supplies the forces. Use
`comm_style brick` and a `bin` or `nsq` neighbor list. If the pair cutoff
is shorter than the tensor model's cutoff or there is no pair style,
set `comm_modify cutoff` to at least the model cutoff plus the neighbor
skin in LAMMPS units. For type-dependent pair cutoffs, use LAMMPS
4 Feb 2025 or newer, or the 29 Aug 2024 stable series from Update 2.

Keep all neighbors required by the model. Restrictions from
`neigh_modify include`, `neigh_modify exclude`, `comm_modify group` or
zero `special_bonds` weights can remove required neighbors.

For message-passing tensor models, use one MPI rank and set
`atom_modify map yes` before reading the system. With a
[full neighborhood](../freeze/freeze.md#choose-the-neighborhood), these
models require a system without ghost atoms.

## Combine with other commands

### Long-range interaction

For a model trained on the short-range part of a fixed-charge interaction,
LAMMPS can add the reciprocal-space term using its KSPACE package. Supply
the charges in the LAMMPS system and match the splitting parameter to the
training data. For example, for a splitting parameter of 0.45 in inverse
distance units, use

```lammps
pair_style deepmd model.pt2
pair_coeff * *
kspace_style pppm 1.0e-5
kspace_modify gewald 0.45
```

The model must already account for the direct-space interaction. Adding a
reciprocal-space term to a model that includes it would count it twice.

### Use of the centroid/stress/atom to get the full 3x3 "atomic-virial"

The [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit) also allows the computation of per-atom stress tensor defined as:

$$dvatom=-\sum_{m}( \mathbf{r}_n- \mathbf{r}_m) \frac{de_m}{d\mathbf{r}_n}$$

Where $\mathbf{r}_n$ is the atomic position of nth atom, $\mathbf{v}_n$ velocity of the atom and $\frac{de_m}{d\mathbf{r}_n}$ the derivative of the atomic energy.

Frozen `.pt2` energy models include per-atom virials.
In LAMMPS, request the per-atom stress with `centroid/stress/atom`.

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
For example, when `water.pt2` is trained against the PBE0 functional, the simulation can be performed under the PBE0-D3 level with the following commands:

```lammps
pair_style hybrid/overlay deepmd water.pt2 dispersion/d3 original pbe0 30.0 20.0
pair_coeff * * deepmd O H
pair_coeff * * dispersion/d3 O H
```

[dp]: https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.143001
[dp-se]: https://dl.acm.org/doi/10.5555/3327345.3327356
[dpspin]: https://doi.org/10.1103/PhysRevB.110.064427
