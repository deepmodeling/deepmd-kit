# Train and compress a DPA4C model

Use DPA4C {cite:p}`Li_2026_DPA4C` for compact local representations with tabulated radial functions at deployment. A single block describes each atom from the positions and species inside its cutoff. Use a second block when the environments of those neighbors also matter. Compare both choices on held-out structures, including any unusual coordination environments expected during simulation.

## Train and test a water model

Use the `water/` directory of the [offline example](../../train/training.md) or a fresh copy of the source tree's `examples/` directory. The {download}`DPA4C Nano input <../../../examples/quickstart/dpa4c.json>` uses the preset `dpa4c-nano-v20261111`.

```bash
dp train quickstart/dpa4c.json
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Check for two steps in `lcurve.out` and the type order `["O", "H"]` in `out.json`. Record the energy and force errors for comparison after compression. The example evaluates a training frame. For a production fit, prepare [energy and force labels](../outputs/energy.md), adjust `type_map` to your elements and use separate training and validation systems.

## Presets

Use `model.preset` to select a configuration from the {ref}`preset catalog <model-presets>`. For instance, `dpa4c-mini-v20261111` has one block and `dpa4c-mini-duo-v20261111` has two. These presets follow the [DPA4 override rules](dpa4.md#presets). An explicit `type_map` replaces the preset's periodic table. Select the version when reproducing an architecture because it also determines settings such as the radial basis and neighborhood normalization.

The `v20261111` presets measure a neighborhood normalization scale from the training data. With `preset_out_bias` supplied, they also reference each atom to an [isolated atom](../outputs/energy.md#isolated-atom-energy-reference) of its element. Check the reference energies when transferring weights to data computed with a different electronic structure method.

The {download}`explicit water input <../../../examples/quickstart/dpa4c_explicit.json>` defines the same Nano model without a preset. It sets `model.descriptor.type` to `dpa4c` and `model.fitting_net.type` to `ener`. The {ref}`DPA4C descriptor reference <model[standard]/descriptor[dpa4c]>` gives the defaults of omitted fields.

Run the explicit version in a fresh copy of the example.

```bash
dp train quickstart/dpa4c_explicit.json -o dpa4c_explicit.out.json
```

Compare the `model` sections of `dpa4c_explicit.out.json` and the preset run's `out.json`. The radial basis, `density_floor`, `vacuum_ref` and both network precisions should agree. The explicit run writes its second checkpoint to `dpa4c_explicit/model.ckpt-2.pt`. Compare predictions using identical weights, frames and electronic states.

## Choose the range and resolution

For the first block, each neighbor $j$ contributes a type-dependent radial amplitude $w$ and a real spherical harmonic $Y_{\ell m}$ to an angular moment at atom $i$,

```math
M_{i,c}^{\ell m} =
\sum_{j \in \mathcal N(i)} w_{Z_i Z_j,c}^{\ell}(r_{ij})
\,Y_{\ell m}(\hat{\mathbf r}_{ij}).
```

Here $Z_i,Z_j$ are the ordered atom types, $r_{ij}$ is the separation, $\hat{\mathbf r}_{ij}$ the bond direction, $\ell$ the degree, $m$ its angular component and $c$ a channel. The radial amplitude includes a smooth cutoff. Contractions within and across degrees produce rotation-invariant features for the fitting network. Further blocks use the neighbors' previous features to weight and orient the messages.

| Setting                  | What changes                                                                                                                                                                                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rcut`                   | One radius in Å for all blocks or one non-increasing radius per block. A two-block model with `[6.0, 5.0]` first gathers neighbors within 6 Å, then reads their environments along bonds within 5 Å. |
| `n_blocks`               | Each additional block extends the range by one more neighbor exchange.                                                                                                                               |
| `channels`, `lmax`       | Scalar width and maximum angular degree. Higher degrees resolve more angular components.                                                                                                             |
| `basis_type`, `n_radial` | Radial basis family and size. Use `bessel/fix` or `gaussian/fix` to freeze the frequencies or centers.                                                                                               |
| `radial_modes`           | With zero modes, ordered type pairs rescale the shared radial profile. Positive values let each pair mix several profiles.                                                                           |

DPA4C takes every eligible neighbor within the cutoff. It has no `sel` setting and never requests a [neighbor survey](../selection/neighbors.md). Use the default neighborhood when [freezing](../../freeze/freeze.md). Bounded export with `--lower-kind nlist` is unsupported.

## Zone bridging

For collisions or strongly compressed structures, use the {download}`water input with ZBL repulsion <../../../examples/training/bridging/input.json>`. The analytical potential uses the physical separation, and a smooth transformation limits short separations in the learned descriptor. Both the ZBL and NLH options follow the [zone bridging rules](dpa4.md#zone-bridging). Test the repulsive wall with short-distance configurations. A model trained without bridging needs [fine-tuning](../../train/finetuning.md) when you add the analytical energy.

Bridging works with native spin or with a [long-range energy](../interactions/long-range.md). Native spin and a long-range energy cannot be used together.

## Native spin

The {download}`magnetic example <../../../examples/properties/spin/native.json>` uses a moment for each magnetic atom and the [spin energy loss](../outputs/spin.md). Set `model.spin.use_spin` in `type_map` order, or name the magnetic elements. Supply all moment vectors at inference, including explicit zero vectors for demagnetized configurations. Nonmagnetic types do not contribute magnetic moments. DPA4C uses the real atom count and does not support virtual spin atoms.

Choose the [spin scheme](../outputs/spin.md#choose-the-spin-representation) from the reference calculation. In `native:nonsoc`, energy is invariant to an independent rotation of all spins. In `native:soc`, bond-projected moments also describe anisotropic interactions. Products of projections on two different bonds can contribute a geometry-dependent Dzyaloshinskii–Moriya term. Its coefficient is constrained by the shared projections, so the model cannot independently set an arbitrary antisymmetric exchange tensor.

In both schemes, reversing all moments preserves the energy and reverses the magnetic forces. Check these symmetries with a pair of zero-field configurations related by moment reversal. A [frame charge and multiplicity](../outputs/spin.md#frame-charge-and-spin-multiplicity) conditions the entire structure and cannot replace the moment vectors.

## Model compression

In the directory of the preset water run, tabulate the radial functions and evaluate the resulting archive.

```bash
dp freeze -c model.ckpt-2.pt -o compressed.pt2 --compress
dp test -m compressed.pt2 -s datasets/water/tiny -n 1
```

Export on the intended device type. For a multi-task checkpoint, select a single task with `--task`. To tune the radial spline spacing in Å for an existing uncompressed archive, use [`dp compress`](../../freeze/compress.md) with `--step`. Smaller spacing makes the table finer and the archive larger.

Compare predictions from the checkpoint and archive on identical frames. Similar aggregate errors alone can hide differences in individual force components. Include virials when validating a model for variable-cell simulations. Keep the checkpoint for [feature extraction](../../inference/embedding.md) and retraining.

### Check whether the model can be compressed

- Use a `float32` descriptor with the standard degree profile. Supported `channels` values are 8, 16, 32, 64 and 128, `lmax` is 2, 3 or 4, and `radial_modes` is 0, 2, 4 or 8. Keep `descriptor.exclude_types` empty.
- If `add_chg_spin_ebd` is enabled, provide `default_chg_spin` for the initial state of the tables. Group frames by state when using compressed tables. For a multi-block model with frame charge and multiplicity on CPU, freeze without compression.
- Default CUDA builds cover the official preset shapes. For other supported combinations, build with `-DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON`.
- For multi-block CUDA compression, use a shared `float32` energy network with `tanh` or `silu`, hidden widths divisible by four, `resnet_dt` false and no width-doubling residuals. Exclude neither atom nor pair types. The exported network must have no frame or atomic parameters and no remaining case embedding. Any long-range term must meet the [CUDA deployment conditions](../interactions/long-range.md#cuda-deployment).

For unsupported combinations, export the uncompressed model. Preserve the exclusions and conditioning required by the training data.

## Run a simulation

Use the [LAMMPS interface](../../third-party/lammps-command.md) with the `.pt2` compiled for the target device. Map LAMMPS types to elements by name. Use `deepmd` for ordinary energy models and `dpa4spin` with `units metal` and `atom_style spin` for native spin. The `/kk` variants require Kokkos with CUDA, and `dpa4spin/kk` requires a compressed DPA4C archive.

Keep communication enabled when freezing for multiple MPI ranks. Multi-block CUDA inference requires a globally bidirectional neighbor list. Every directed bond must have a reverse bond with the opposite displacement, including across periodic boundaries. For distributed neighbor lists, the reverse bond can be on a different rank.
