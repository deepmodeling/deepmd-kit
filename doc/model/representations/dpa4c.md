# Train and compress a DPA4C model

Use DPA4C {cite:p}`Li_2026_DPA4C` for compact local representations with tabulated radial functions at deployment. A single block describes each atom from the positions and species inside its cutoff. Use a second block when the environments of those neighbors also matter. Compare both choices on held-out structures, including any unusual coordination environments expected during simulation.

## Train and test a water model

Follow the {doc}`water quickstart </examples/quickstart/README>` through the two-frame test using the {download}`DPA4C Nano input <../../../examples/quickstart/dpa4c.json>`. Keep `model.ckpt-2.pt` for compression. For a production fit, prepare [energy and force labels](../outputs/energy.md), set `type_map` to your elements and use separate training and validation systems.

## Presets

The water input selects `dpa4c-nano-v20261111`. To compare one block with two at the Mini size, use `dpa4c-mini-v20261111` and `dpa4c-mini-duo-v20261111`. The version determines settings such as the radial basis and neighborhood normalization. See the {ref}`preset catalog and override rules <model-presets>`.

The `v20261111` presets measure a neighborhood normalization scale from the training data. With `preset_out_bias` supplied, they also reference each atom to an [isolated atom](../outputs/energy.md#isolated-atom-energy-reference) of its element. Check the reference energies when transferring weights to data computed with a different electronic structure method.

The {download}`explicit water input <../../../examples/quickstart/dpa4c_explicit.json>` defines the same Nano model without a preset. It sets `model.descriptor.type` to `dpa4c` and `model.fitting_net.type` to `ener`. The {ref}`DPA4C descriptor reference <model[standard]/descriptor[dpa4c]>` gives the defaults of omitted fields.

Run the [explicit configuration](../../train/training.md#compare-the-other-inputs) in a fresh copy of the example.
Compare `model.type_map`, `model.descriptor` and `model.fitting_net` in each run's `out.json`. Check the radial basis, `density_floor`, `vacuum_ref` and both network precisions. Matching settings do not guarantee identical weights from independent training runs.

## Choose the range and resolution

For the first block, each neighbor $j$ contributes a type-dependent radial amplitude $w$ and a real spherical harmonic $Y_{\ell m}$ to an unnormalized angular moment at atom $i$,

```math
M_{i,c}^{\ell m} =
\sum_{j \in \mathcal N(i)} w_{Z_i Z_j,c}^{\ell}(r_{ij})
\,Y_{\ell m}(\hat{\mathbf r}_{ij}).
```

Here $Z_i,Z_j$ are the ordered atom types, $r_{ij}$ is the separation, $\hat{\mathbf r}_{ij}$ the bond direction, $\ell$ the degree, $m$ its angular component and $c$ a channel. The radial amplitude includes a smooth cutoff. The model normalizes scalar and higher-degree moments separately. Contractions within and across degrees produce rotation-invariant features for the fitting network. Further blocks use the neighbors' previous features to weight and orient the messages.

| Setting                  | What changes                                                                                                                                                                                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rcut`                   | One radius in Å for all blocks or one non-increasing radius per block. A two-block model with `[6.0, 5.0]` first gathers neighbors within 6 Å, then reads their environments along bonds within 5 Å. |
| `n_blocks`               | Each additional block extends the range by one more neighbor exchange.                                                                                                                               |
| `channels`, `lmax`       | Scalar width and maximum angular degree. Higher degrees resolve more angular components.                                                                                                             |
| `basis_type`, `n_radial` | Radial basis family and size. Use `bessel/fix` or `gaussian/fix` to freeze the frequencies or centers.                                                                                               |
| `radial_modes`           | Ordered type pairs scale and shift each shared radial profile. Positive values add a pair-specific mixture of extra profiles.                                                                        |

For native spin or compression, omit `degree_channels`. Set `channels` and `lmax` to select a standard profile. An explicit list of widths selects a custom profile even if the widths match a standard one.

DPA4C takes every eligible neighbor within the cutoff. Omit `sel`. Even an explicit `"sel": "auto"` leaves the neighborhood complete and skips the [neighbor survey](../selection/neighbors.md). [Freezing](../../freeze/freeze.md) preserves this neighborhood.

## Zone bridging

For collisions or strongly compressed structures, use the {download}`water input with ZBL repulsion <../../../examples/training/water/bridging.json>`. The analytical potential uses the physical separation, and a smooth transformation limits short separations in the learned descriptor. Both the ZBL and NLH options follow the [zone bridging rules](dpa4.md#zone-bridging).

With one training process, this example starts from scratch and uses one frame at each of two steps. No pair can fill the three distance intervals required by the default `bridging_support`, so each data edge stays at its covalent bond length.
Test the repulsive wall with short-distance configurations. A model trained without bridging needs [fine-tuning](../../train/finetuning.md) when you add the analytical energy.

Bridging works with native spin or with a [long-range energy](../interactions/long-range.md). Native spin and a long-range energy cannot be used together.

## Native spin

Use the {download}`NiO example <../../../examples/properties/spin/native.json>` with the [spin energy loss](../outputs/spin.md). Choose the [native spin scheme](../outputs/spin.md#choose-the-spin-representation) from the reference calculation.

In `native:soc`, bond-projected moments describe anisotropic interactions. Products of projections on two different bonds can contribute a geometry-dependent Dzyaloshinskii–Moriya term. Its coefficient is constrained by the shared projections, so the model cannot independently set an arbitrary antisymmetric exchange tensor.

## Model compression

### Check whether the model can be compressed

Use a standard `float32` descriptor profile and keep
`descriptor.exclude_types` empty. See the
[compression guide](/skills/deepmd-freeze/references/compression.md#choose-a-compatible-model)
for eligible shapes and target requirements. Custom degree channels
prevent tabulation.

For a table that depends on electronic state, set the total charge
and spin multiplicity with `--charge-spin Q M` or verify the common
model default before freezing. The resulting program fixes that
state. Use uncompressed weights with variable conditions to compare
different states.

### Compress and check the water model

From the preset water run directory, export on the intended device type. Choose a fresh output name if `compressed.pt2` already exists. For a multi-task checkpoint, select a single task with `--task`.

```bash
dp freeze -c model.ckpt-2.pt -o compressed.pt2 --compress &&
dp test -m compressed.pt2 -s datasets/water/tiny
```

Run the [Python prediction and export check](/skills/deepmd-predict/references/model-artifacts.md#check-the-export) with `compressed.pt2` in place of `model.pt2`. Compare its energy, forces and virial with those from the same checkpoint on identical frames and electronic states. Similar aggregate errors can hide changes in individual components.

Keep the checkpoint for [feature extraction](/skills/deepmd-predict/references/features.md),
retraining and preparing another package.

## Run a simulation

Use the [LAMMPS interface](../../third-party/lammps-command.md) with a `.pt2` compiled for the target device. Map LAMMPS types to elements by name. Use `deepmd` for ordinary energy models and `dpa4spin` with `units metal` and `atom_style spin` for native spin.

The NiO example uses `float64` for both networks. Freeze it without
compression for the host `dpa4spin` style. For `dpa4spin/kk`, enable
SPIN and CUDA Kokkos in LAMMPS. Verify the
[MPI and CUDA requirements](../../third-party/lammps-command.md#run-on-multiple-ranks-or-cuda-devices)
before starting a run. A multi-block interaction can depend on sites
in another domain. Check the program's exchange requirements at the
intended rank count.
