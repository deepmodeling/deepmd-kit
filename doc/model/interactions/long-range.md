# Add long-range interactions with latent charges

Use `model.long_range` with a [DPA4 or DPA4.5](../representations/dpa4.md) or [DPA4C](../representations/dpa4c.md) energy model when interactions beyond the local environment matter. A second network reads the descriptor of each atom and predicts one or more charges. Train both networks with the available energy, force and virial labels. The water example uses only energies and forces. No atomic charge labels are needed.

## Train on a periodic system

Run the {download}`periodic water input <../../../examples/training/long_range/input.json>` from a fresh copy of the source tree's `examples/` directory. It uses a DPA4C Nano energy model with a latent Ewald summation kernel and a neutral charge constraint.

```bash
dp train training/long_range/input.json &&
dp test -m long_range/model.ckpt-2.pt -s datasets/water/validation -n 1
```

Check the `model.long_range` section of `out.json` and the energy and force errors on the test frame. To compare against a sum of Gaussians, replace the entire `model.long_range.kernel` object with `{"type": "sog"}` and train in a separate directory. For a physical assessment, compare against a local model across cell sizes or fragment separations absent from the fit.

## Choose the interaction

The {ref}`charge network <model[standard]/long_range[latent_charge]/charge_net>` takes the same descriptor, frame parameters and atomic parameters as the energy fitting network. The `charge_net` settings `activation_function`, `resnet_dt` and `precision` default to the corresponding energy fitting settings. Set `model.long_range.channels` to the number of charges per atom. The channels use the same kernel and interact independently.

For a frame without periodic images, the energy in eV is

```math
E = \sum_i E_i^{\rm local}
   + k_e \sum_{i<j}\sum_{c=1}^{C} q_i^c q_j^c K(r_{ij}).
```

Here $q_i^c$ is the charge on atom $i$ in channel $c$ in units of the elementary charge, $C$ is the channel count, $r_{ij}$ is in Å, $K$ is in Å⁻¹ and $k_e \approx 14.3996$ eV Å. The direct sum counts each distinct pair once, has no self term and takes quadratic work in the number of atoms. Each atom receives half of each pair energy.

Forces and virials include both the direct kernel derivative and the response of the charges to the environment. This distinction matters when comparing kernels. Even a constant offset between kernels can change forces through the geometry-dependent charges.

### Kernels

Choose the {ref}`kernel <model[standard]/long_range[latent_charge]/kernel>` to match the desired distance dependence. Its parameters train with the charge network unless `kernel.trainable` is false.

- Latent Ewald summation (`les`) uses $K(r)=\operatorname{erf}(\alpha r)/r$. The positive inverse width `alpha` is in Å⁻¹. The kernel tends to $2\alpha/\sqrt{\pi}$ at contact and to $1/r$ at large distances.
- A sum of Gaussians (`sog`) uses $K(r)=\sum_m a_m\exp[-r^2/(2\sigma_m^2)]$. Widths $\sigma_m$ are positive in Å. Amplitudes $a_m$ are in Å⁻¹ and may have either sign.

If you set `width`, supply `amplitude` as one shared value or one value per width. Otherwise the model generates `n_gaussian` widths starting at `base_width` with a common ratio `width_ratio` of $b>1$. For generated widths you can supply `amplitude` or use the default $a_m=\sqrt{2/\pi}\ln(b)/\sigma_m$. With the default widths and amplitudes the initial kernel follows $1/r$ up to a nearly constant offset from a few times `base_width` to a fraction of the widest Gaussian. If you change the spacing or number of terms, compare the kernel and its derivative with the intended interaction.

### Total charge

Omitting {ref}`charge_constraint <model[standard]/long_range[latent_charge]/charge_constraint>` leaves every channel unconstrained. When supplied, the constraint acts on a single zero-based `channel` (channel 0 by default). For $N$ real atoms and total charge $Q$, it shifts each charge in that channel by $(Q-\sum_i q_i)/N$. Matching the total alone does not determine a unique atomic charge partition.

| `source`      | Total charge in units of the elementary charge                                                                                                                                                     |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `neutral`     | Zero in each frame.                                                                                                                                                                                |
| `charge_spin` | First entry of the frame's `[charge, multiplicity]` pair. Enable `descriptor.add_chg_spin_ebd` and supply the [frame state](../outputs/spin.md#frame-charge-and-spin-multiplicity) or its default. |
| `fparam`      | Column `fparam_index` of the frame parameters. This zero-based index must be smaller than `fitting_net.numb_fparam`.                                                                               |

Enabling a charge embedding alone leaves the latent charges unconstrained. To condition the descriptor and constrain the charge network with the same frame input, also set `charge_constraint.source` to `charge_spin`.

## Periodic systems

A model with `periodic` false rejects a periodic cell. With `periodic` true, a frame without a cell still uses the direct sum. For a frame with lattice vectors as rows of $B$ and volume $V=|\det B|$, write $\mathbf k=2\pi B^{-1}\mathbf n$ for integer column vectors $\mathbf n$. The long-range contribution is

```math
\begin{aligned}
\hat{\rho}_c(\mathbf k) &= \sum_i q_i^c e^{i\mathbf k\cdot\mathbf r_i},\\
E_{\rm long} &= k_e\left[
\frac{1}{2V}\sum_{\mathbf k\ne 0}\hat K(\mathbf k)
\sum_c|\hat{\rho}_c(\mathbf k)|^2
-\frac{K(0)}{2}\sum_{i,c}(q_i^c)^2
\right].
\end{aligned}
```

The subtraction removes each charge's free-space self interaction. Omitting the zero mode corresponds to a uniform compensating background for any channel with net charge. This convention differs from imposing a charge constraint.

For $k=|\mathbf k|$, the LES transform is $4\pi e^{-k^2/(4\alpha^2)}/k^2$. The SOG transform is $\sum_m a_m(2\pi)^{3/2}\sigma_m^3e^{-\sigma_m^2k^2/2}$. The slowest decay sets the wave-number cutoff $k_{\max}$ through `kspace_tolerance`, a relative weight strictly between 0 and 1. Set `decouple_k_grid` to true to retain the initial cutoff as the kernel parameters change.

Choose {ref}`k_grid_mode <model[standard]/long_range[latent_charge]/k_grid_mode>` for periodic training.

| Mode     | Calculation and checks                                                                                                                                                                                                                             |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pme`    | The default smooth particle-mesh Ewald calculation spreads charges on a mesh with B-splines of order `pme_order`, at least 2. The maximum spacing defaults to $0.75\pi/k_{\max}$ in Å. A positive `pme_spacing` overrides this estimate.           |
| `ragged` | Enumerate reciprocal vectors within the cutoff for each frame. This provides a direct reference for a mesh convergence check.                                                                                                                      |
| `fixed`  | Share an integer grid across the batch. The training statistics set the bounds unless `k_grid_bounds` gives three nonnegative integers, at least one positive. A warning indicates a cell needs vectors outside the grid and its sum is truncated. |

When frames share a PME mesh, the longest lattice vector in each direction across the batch sets the resolution in that direction.
Grouping a small cell with a larger one can refine the small cell's mesh and change its energy, forces and virial.
Check the same frame alone and in a mixed batch with identical weights. Reduce `pme_spacing` if the differences exceed your accuracy requirements.

Frozen models use PME for periodic frames, even after `fixed` or `ragged` training. Compare the exported energies, forces and virials with the checkpoint.

## Training and inference

Use the [energy loss](../outputs/energy.md). For periodic models with the PME mesh, [training compilation](../../train/training-advanced.md#compile-training) is optional on CPU. [Freeze](../../freeze/freeze.md) to `.pte` or `.pt2` for prediction. DPA4C compression tabulates the descriptor and retains the charge network.

### Compatible combinations

- Use [zone bridging](../representations/dpa4.md#zone-bridging) for analytical short-range repulsion. A long-range module cannot be combined with an atomic spin model, a property fitting or a tabulated ZBL potential.
- `descriptor.exclude_types` removes local descriptor interactions while retaining the long-range pair interaction. `pair_exclude_types` removes the pair from both terms and is restricted to nonperiodic models. `atom_exclude_types` is unsupported.
- For a [linear combination](linear.md), put `pair_exclude_types` on the composition. If one term has a periodic long-range module, it must be the only term with a long-range module.

### CUDA deployment

For a multi-rank simulation or a periodic `deepmd/kk` run, export a [compressed DPA4C model](../representations/dpa4c.md#model-compression) to `.pt2` on CUDA. Keep `--lower-kind auto`, `DP_AMP_INFER=0` and `DP_TF32_INFER=0`. The CUDA long-range operator supports LES and SOG with up to 32 Gaussians, B-spline orders up to 12, no pair exclusions and no frame or atomic parameters in the charge network.

With a bridge or multiple blocks, use one charge channel. Both `fitting_net` and `long_range.charge_net` must meet the [fused network requirements](../representations/dpa4c.md#check-whether-the-model-can-be-compressed).

A single block without bridging can use up to eight charge channels and run the networks separately from the descriptor. The separate energy network must not require frame or atomic parameters, active experts or an additional vacuum descriptor.

After export, run `dp show model.pt2 deployment` with your archive name. Check that `lower_input_kind` is `dpa_canonical` and `canonical_has_long_range` is true. If the model cannot meet these requirements, export without compression and run on one rank.

### LAMMPS

Use the [LAMMPS interface](../../third-party/lammps-command.md) with a `.pt2` archive. Set all three boundaries to periodic for a cell, or use only nonperiodic boundaries for the direct sum. Mixed periodic and nonperiodic directions are unsupported. Enable the atom map with `atom_modify map yes` so periodic images can be associated with their owners. A model carrying this interaction already includes the long-range energy. Adding a separate electrostatic solver for the same charges would count it twice.

Without the CUDA long-range operator, use a single MPI rank and the host `deepmd` pair style for periodic systems. With that operator and MPI support, each rank gathers the system's positions and charges and evaluates its share of the interaction. For model deviation with a long-range term, include it in every model for nonperiodic `deepmd` runs and all `deepmd/kk` runs.
