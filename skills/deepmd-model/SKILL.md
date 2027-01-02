---
name: deepmd-model
description: Choose an energy model, compare DPA4.5 and DPA4C presets, set charge and spin multiplicity or isolated-atom energies, and configure SE, DPA-1, DPA-2, DPA-3, short-range and long-range interactions, spins or energy Hessians.
license: LGPL-3.0-or-later
---

# Choose and configure an interatomic potential

An energy model describes each atom's environment and fits an energy
contribution to it. The sum gives the frame energy in eV. Its derivatives
give forces in eV/Å and virial in eV. For tensor, property or electronic
targets, start with `dp skills read deepmd-properties`.

## Choose a starting point

| Requirement                                                                     | Start here                                                                                                                                       |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| A compact local model with radial tables for deployment                         | DPA4C Nano. Try a two-block Duo preset if the environments of neighbors matter. Run `dp skills read deepmd-model references/dpa4c.md`.           |
| Directional message passing with control over angular resolution at each layer  | DPA4.5 Nano. This family also conditions on frame charge and spin multiplicity by default. Run `dp skills read deepmd-model references/dpa4.md`. |
| Separate bond and angle neighborhoods                                           | DPA-3. Run `dp skills read deepmd-model references/dpa3.md`.                                                                                     |
| Per-element neighbor limits, type embeddings, attention or combined descriptors | SE, DPA-1, DPA-2 and hybrid models. Run `dp skills read deepmd-model references/descriptors.md`.                                                 |
| Repulsive contacts, tabulated interactions, sums or QM/MM corrections           | Run `dp skills read deepmd-model references/short-range.md`.                                                                                     |
| Periodic or isolated latent-charge terms                                        | Run `dp skills read deepmd-model references/long-range.md`.                                                                                      |
| Magnetic moments and magnetic forces                                            | Run `dp skills read deepmd-model references/spin.md`.                                                                                            |
| Full energy Hessians or projected supervision                                   | Run `dp skills read deepmd-model references/curvature.md`.                                                                                       |

A preset defines an architecture. For installed preset names and versions,
run `dp doc-train-input > fields.rst` and read the preset list at the
start of the file. For learned weights, inspect the checkpoint with
`dp show model.ckpt.pt descriptor fitting-net type-map --json`.
`model.ckpt.pt` points to the latest checkpoint. To inspect a specific
step, choose its numbered file, such as `model.ckpt-2.pt` below. Preserve
the selected task's architecture and input conditions when reusing
weights. See `dp skills read deepmd-finetune`.

## Train and test on two water frames

In a new directory, run `dp skills example water` and `cd water`.
Follow **Train the potential** in `quickstart/README.md` or use its
existing CPU checkpoint. Inspect the resolved networks and check both
frames.

```bash
export DEVICE=cpu
dp show model.ckpt-2.pt descriptor fitting-net type-map --json
dp test -m model.ckpt-2.pt -s datasets/water/tiny
```

Expect `dpa4c`, `ener`, type order O then H and finite energy and force
errors on both training frames. The other inputs in `quickstart/`
are `dpa4c_explicit.json` for the same architecture without a preset and
`dpa4.5.json` and `dpa4.5_explicit.json` for DPA4.5. See **Compare model inputs** in
`quickstart/README.md` for the other runs.

For your data, copy the chosen input. Set `model.type_map` in model index
order and `training.training_data.systems` to your data directories.
The water example maps O to 0 and H to 1. Supply each system's
`type_map.raw` to map local indices by name. Check the labels, weights,
schedule and validation split with `dp skills read deepmd-data` and
`dp skills read deepmd-train`.

## Check what the model will use

- An explicit type map replaces the preset's 118-element map. Within a descriptor or
  fitting network of the same type, each explicit key replaces its
  preset value, including an entire list. Changing component type
  replaces that component. Keep only intentional overrides alongside
  `model.preset`. Inspect the expanded `model` in `out.json` or the
  file named by `dp train -o`. See `fields.rst` for definitions and defaults.
- Both Nano presets use all eligible neighbors inside 6 Å, including
  periodic images. DPA4.5 and DPA4C skip the preliminary
  scan for neighbor limits and minimum distance. They still compute
  density and energy bias statistics as needed. Components with bounded selections
  can request a scan per relevant task.
  To check short contacts and counts on dense structures, run
  `dp neighbor-stat -s datasets/water/tiny -r 6.0 --mixed-type`,
  replacing the example path and radius. Compare candidate sizes on
  the same validation systems, including rare states, and measure time
  and memory on the intended device.
- DPA4.5 conditions on charge and multiplicity by default and assumes
  a neutral singlet `[0, 1]` for missing states. For DPA4C, enable
  `model.descriptor.add_chg_spin_ebd` explicitly. For a fresh fit, set
  `model.descriptor.default_chg_spin` to `null` to require every state.
  Prepare and verify the inputs with
  `dp skills read deepmd-data references/molecules.md`.
- To enforce isolated-atom energies, supply `model.preset_out_bias.energy`
  and enable `model.fitting_net.vacuum_ref`. Check each element in its
  reference state with `dp skills read deepmd-model references/reference-energies.md`.
- Use `charge_spin` for the total charge and spin multiplicity of a frame.
  For magnetic moments use `spin` in μB per atom, with `force_mag` labels
  in eV/μB where available. Atomic spin models and latent-charge
  long-range terms require separate models.
- A complete Cartesian energy Hessian is a matrix in eV/Å². A Hessian
  vector product is a projection. Keep the cell, atom order and
  electronic state fixed when checking coordinate derivatives. Check
  deployment requirements with `dp skills read deepmd-freeze`.
