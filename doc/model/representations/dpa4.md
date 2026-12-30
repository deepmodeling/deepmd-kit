# Choose and train DPA4 or DPA4.5

DPA4 (SeZM) {cite:p}`Li_2026_DPA4` exchanges directional information between neighboring atoms. Each interaction block resolves angular features about the bond axis. The resulting scalar features can feed an [energy fit](../outputs/energy.md) or a [property fit](../outputs/property.md). For an energy model, rotating the structure rotates the forces and leaves the energy unchanged.

DPA4.5 presets enforce reflection symmetry and distinguish electronic states by frame charge and spin multiplicity. Choose [DPA4C](dpa4c.md) for a compact descriptor that supports radial tabulation. Compare validation errors and simulation cost on representative structures before choosing a size.

## Train and test one configuration

Run the {download}`DPA4.5 Nano water input <../../../examples/quickstart/dpa4.5.json>` from a fresh copy of the [offline water example](../../train/training.md) or the source tree's `examples/` directory. It uses the same two water frames and element order as the [DPA4C example](dpa4c.md).

```bash
dp train quickstart/dpa4.5.json -o dpa4.5.out.json
dp test -m dpa4.5/model.ckpt-2.pt -s datasets/water/tiny -n 1
```

Check for two training steps in `dpa4.5.out` and finite energy and force errors on the first training frame. Inspect the resolved preset in `dpa4.5.out.json`. For your own data, set `model.type_map` to your element symbols and choose separate training and validation systems. Both [standard and mixed-type data](../../data/system.md) are supported.

## Presets

Set `model.preset` to a name from the {ref}`preset catalog <model-presets>`, for example `dpa4.5-nano-v20261111`. A preset defines the architecture. Use a [pretrained model](../selection/pretrained.md) to initialize learned weights.

- An explicit `type_map` replaces the preset's periodic table. For water, `["O", "H"]` maps oxygen to 0 and hydrogen to 1.
- Explicit `descriptor` and `fitting_net` fields override individual preset fields. A list replaces the whole list. Changing the component type replaces the entire component configuration. An alias of the same type preserves the other settings.
- For [multi-task training](../../train/multi-task-training.md), a preset alongside `model_dict` supplies the base for each task and the components it references in `shared_dict`. A task can specify its own preset. See the {download}`shared water model <../../../examples/training/multitask/input.json>`.

Without a preset, `model.type` equal to `dpa4` selects the DPA4 descriptor and `dpa4_ener` fitting by default. For a property target, choose a `property` fitting and the matching loss, as in the {download}`orbital energy example <../../../examples/properties/bands/input.json>`. A property fit can use the same close-contact geometry as an energy fit. Only the energy fit adds analytical repulsion or supports [long-range latent charges](../interactions/long-range.md).

### Frame state and energy reference

DPA4.5 presets enable `descriptor.add_chg_spin_ebd`. Store one `[charge, multiplicity]` pair per frame in `set.*/charge_spin.npy`, with shape `(nframes, 2)`. Frames without this input use `descriptor.default_chg_spin`, a neutral singlet `[0, 1]` in these presets. Supply the same state at inference. [Frame charge and multiplicity](../outputs/spin.md#frame-charge-and-spin-multiplicity) describe the whole system. Per-atom magnetic moments require the [spin model](#spin).

With `preset_out_bias` providing isolated-atom energies, the DPA4.5 energy fitting uses `vacuum_ref` to reference each atom to the isolated atom of its element. The reference state comes from the element's entry or, when absent, the descriptor's default state. Use energies computed with the same reference method as the training labels. See [isolated-atom energy references](../outputs/energy.md#isolated-atom-energy-reference).

### Range and angular resolution

The {ref}`descriptor reference <model[dpa4]/descriptor[dpa4]>` gives all fields and defaults. Use the following choices to control the representation.

| Parameter                  | Physical or numerical effect                                                                                                                                                        |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rcut`                     | One cutoff in Å or one per interaction block. Each block uses all eligible neighbors within its cutoff. Omit `sel`.                                                                 |
| `channels`, `focus_dim`    | Feature width per angular coefficient and message width. A zero `focus_dim` uses `channels`.                                                                                        |
| `basis_type`, `n_radial`   | Family and number of radial basis functions. A `/fix` suffix keeps the Bessel frequencies or Gaussian centers fixed.                                                                |
| `n_blocks`, `lmax`, `mmax` | Depth, maximum angular degree and maximum absolute order around a bond axis when using constant resolution.                                                                         |
| `l_schedule`, `m_schedule` | Per-block degrees and orders. The length of `l_schedule` gives the depth and overrides `n_blocks`. Its entries replace `lmax`. Each order must be at most the corresponding degree. |
| `mixing_layers`            | Message depth, either one value or one entry per block.                                                                                                                             |

DPA4 and DPA4.5 never request a [neighbor survey](../selection/neighbors.md). Even `"sel": "auto"` leaves the neighborhood and its normalization unchanged.

DPA4.5 sets `l_schedule` in the preset. When raising the degree between blocks, leave `full_attn_res` and `block_attn_res` at `none`. If you change the depth, update all per-block lists together.

## Zone bridging

For close contacts, add `bridging_method` to `model`. Use chemical element symbols in `type_map`. The analytical repulsion acts at the physical separation $r$ while the learned energy reads a smoothly limited separation $\tilde r$. The total energy of an isolated system with these two contributions is

```math
E = E_{\rm learned}(\{\tilde r_{ij},\hat{\mathbf r}_{ij}\})
  + \sum_{i<j} V_{Z_i Z_j}(r_{ij}).
```

Here $Z_i$ is the atomic number and $\hat{\mathbf r}_{ij}$ is the unchanged bond direction. Select `zbl` for universal Ziegler–Biersack–Littmark screening or `nlh` for pair-specific screening. Each potential subtracts its cubic Taylor polynomial at the end radius, so its value and first three derivatives vanish there. The end radius is `bridging_truncation` times the pair's covalent bond length.

The learned term has a separate transition determined by the training contacts. For each element pair, take the shortest separation in each frame. Order the distinct minima from smallest to largest. The entry at rank `bridging_support`, capped at the covalent bond length, defines the data edge $e$. If too few minima are available, the covalent bond length sets the edge.

With `bridging_clamp` equal to $a$, the descriptor reads the physical distance above $e$. Below $e$ it transitions smoothly to the constant $(1+a)e/2$ at and below $r=ae$. Set `bridging_clamp` to `null` to disable this transformation.

Bridging keeps the training frames. Include close contacts or dimer scans to constrain the transition region. If you add bridging to a trained model, [fine-tune](../../train/finetuning.md) it because the analytical term changes the energy the network must fit. Verify energy and force curves across the transition.

The bundled NLH table is modified material. DeePMD-kit refits the reference data of K. Nordlund, G. Hobler and S. Lehtola {cite:p}`Nordlund_Zenodo_2024_v1` (v1.0, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) for this truncation, using their screening function and its erratum {cite:p}`Nordlund_PhysRevA_2025_v111_p32818,Nordlund_PhysRevA_2025_v112_p59901`. Pairs containing an element heavier than uranium use normalized ZBL coefficients.

## Spin

For magnetic labels, set `loss.type` to `ener_spin` and supply the [atomic moments and magnetic forces](../outputs/spin.md). Enable `descriptor.use_env_seed` and set `model.spin.use_spin` by element name, type index or a Boolean mask in `type_map` order. Choose the [spin scheme](../outputs/spin.md#choose-the-spin-representation) to match the treatment of spin–orbit coupling in the reference calculation.

DPA4 uses the moments of real atoms. Supply one vector per atom, including explicit zeros for zero moments. The model ignores vectors on nonmagnetic types. The magnetic force is $-\partial E/\partial\mathbf s_i$ in energy per unit of the input moment $\mathbf s_i$. In zero field, reversing all moments preserves the energy and reverses the magnetic forces.

Native spin can be combined with zone bridging. A spin-free checkpoint can [initialize a native-spin fit](../../train/finetuning.md#initializing-native-spin-from-a-spin-free-checkpoint) with matching architecture and element order. Validate the magnetic response after training.

## Mixture of experts (MoE)

For DPA4.5 training across tasks, chemical elements or frame states, add `"moe": {}` to the descriptor, the energy fitting or both. The {ref}`MoE settings <model[dpa4]/descriptor[dpa4]/moe>` control the router and element-specific weights. By default each element in `type_map` has its own weights. Use `element` to select a subset. Keep `dim_case_embd` at zero for a fitting network with experts. This feature is experimental. Keep the original training environment for checkpoint recovery.

### Merging an MoE model

Before deployment, merge an active router for the desired task and electronic state. Run the {download}`two-task example <../../../examples/training/experts/input.json>` from a fresh copy of the source tree's `examples/` directory. The example trains for four steps.

```bash
dp train training/experts/input.json
dp moe-merge experts/model.ckpt-4.pt --task water_1 --elements O H --charge-spin 0 1 -o water_1.pt
dp test -m water_1.pt -s datasets/water/validation -n 1
```

- `--task` selects one task from a multi-task checkpoint. A merged file contains a single task.
- `--charge-spin` selects the state for a conditioned descriptor router. Omit it for the trained default. Merge separately for each required state. The merged inference default changes with the selected state, while the isolated-atom references retain their original conditions.
- `--elements O H` preserves the individual weights for oxygen and hydrogen. Use `--elements all` for all elements. The remaining elements use shared weights. Omitting the option keeps only the shared weights.

During training, `mat_prob` controls the fraction of frames evaluated with shared weights to prepare for merging without `--elements`. If this probability is zero, retain the element weights. Test the merged model on the target task before [freezing](../../freeze/freeze.md) or [fine-tuning](../../train/finetuning.md#new-tasks-of-an-moe-model). A merged file contains weights for initialization and lacks the training state needed for a restart.

## Inference precision and performance

Training and inference precision are independent. On a CUDA device with native bfloat16 support, `descriptor.use_amp` enables mixed-precision training. See [training precision](../../train/training-advanced.md#mixed-precision) for overrides. For [feature extraction](../../inference/embedding.md) from a spin-free model, keep the checkpoint.

[Freeze](../../freeze/freeze.md) an energy checkpoint on the target device type with the default neighborhood selection. DPA4 and DPA4.5 require full neighborhoods and do not support `--lower-kind nlist` or `--compress`. For force-sensitive simulations, keep `DP_TF32_INFER` and `DP_AMP_INFER` at `0` during export. Changing these settings after export requires rebuilding the `.pt2`. Compare energies, forces and virials on the same frames before and after export.

Use the [LAMMPS interface](../../third-party/lammps-command.md) with `deepmd` for ordinary energy models or `dpa4spin` for native moments. Enable an atom map and map each LAMMPS atom type to its element by name. Keep the communication program when exporting for multiple MPI ranks. DPA4 models with [long-range latent charges](../interactions/long-range.md) require a single rank.
