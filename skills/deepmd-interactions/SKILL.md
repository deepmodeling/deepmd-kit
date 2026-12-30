---
name: deepmd-interactions
description: Train and check LES or SOG long-range potentials, native and virtual atomic spins, full energy Hessians and Hessian-vector products (HVPs).
---

# Choose an interaction or energy derivative

Start with the quantity you have. Each guide includes a two-step run
using the installed package and a check on a reloaded checkpoint. Start
each guide in a fresh directory. Run its commands in order unless a
step calls for a separate copy.

| Goal                                                                         | What to supply                                                                            | Guide                                                         |
| ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Fit interactions beyond the descriptor cutoff                                | Ordinary total energy, force or virial labels and the correct boundary conditions         | `dp skills read deepmd-interactions references/long-range.md` |
| Predict energy and magnetic forces for specific atomic moments               | One vector per atom in μB, optionally magnetic force labels in eV/μB                      | `dp skills read deepmd-interactions references/spin.md`       |
| Evaluate a Cartesian Hessian or train on full matrices or random projections | A differentiable energy checkpoint for prediction, full matrices in eV/Å² for supervision | `dp skills read deepmd-interactions references/curvature.md`  |

For a molecule specified by total charge and spin multiplicity, use the
frame condition `charge_spin`. Atomic moments and a constraint on
learned charges each require separate settings. Read the molecular data
guide for the field order, defaults and nonperiodic input.

```sh
dp skills read deepmd-data references/molecules.md
```

Use a separate model for atomic spins and for latent-charge long-range
interactions. Include the complete interaction when checking its
energy derivatives. Keep the cell, type order and any electronic
conditions fixed for coordinate differences. Compare with independent
reference data before using a trained model for simulation.
