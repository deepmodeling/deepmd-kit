# Fit energies and forces for magnetic configurations

A spin model takes a magnetic moment vector $\mathbf S_i$ for each atom
in addition to its position $\mathbf r_i$. Two derivatives of the same
energy give the atomic force and the magnetic force.

```math
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}, \qquad
\mathbf F_i^{\rm mag}=-\frac{\partial E}{\partial\mathbf S_i}.
```

The magnetic force has three components and can change the moment's
magnitude as well as its direction. A torque alone does not supply this
derivative.

## Prepare the spin data

Add these arrays to each `set.*` directory of the
[energy dataset](energy.md). Keep all real atoms in coordinate
order and use zero vectors for nonmagnetic types.

| File            | Role                 | Shape                  | Unit                |
| --------------- | -------------------- | ---------------------- | ------------------- |
| `spin.npy`      | Input moment         | `(nframes, natoms, 3)` | $\mu_B$             |
| `force_mag.npy` | Magnetic force label | `(nframes, natoms, 3)` | $\mathrm{eV}/\mu_B$ |

The two trailing axes can be flattened in atom order. The NiO example
stores 96 values per frame for 32 atoms. Use `.reshape(-1, 32, 3)` to
recover the vectors before selecting a frame.

Set `model.spin.use_spin` to the magnetic types. For `type_map` ordered
as `["Ni", "O"]`, any of `["Ni"]`, `[0]` and `[true, false]` selects
nickel alone. The magnetic mask depends on the type. A magnetic site
whose moment is zero still belongs to the selection.

## Choose the spin representation

**Virtual sites.** SE-A, DPA-1, DPA-2 and DPA-3 use the `deepspin`
scheme {cite:p}`Yang_PhysRevB_2024_v110_p64427`. Set `virtual_scale`
in `model.spin` to a displacement per unit moment, in Å/$\mu_B$. Use a
single value, one per type, or one per magnetic type in `type_map` order.
The model places a virtual site at $\mathbf r_i+c_i\mathbf S_i$, with
$c_i$ the corresponding scale. Supply only the real atoms in the data.

To check the [virial](energy.md#forces-and-virials), strain the
cell at fixed fractional positions of the real atoms and fixed Cartesian
magnetic moments. Rebuild the virtual sites after each strain.

SE-A duplicates the per-type [neighbor limits](../selection/neighbors.md) for the virtual
types. Mixed-type descriptors keep the specified capacity, so allow for
the extra neighbors. A zero moment puts the virtual site on its parent.
DeepSpin adds `env_protection` to the radial denominator, with a default
of 1e-6 Å. An explicit zero disables this protection and can give nonfinite
predictions for coincident sites. Restart retains the recorded value when
the input omits it.

**Native spin.** [DPA4 and DPA4.5](../representations/dpa4.md#spin) and
[DPA4C](../representations/dpa4c.md#native-spin) use real atoms and their moment vectors
directly. Set `model.spin.scheme` to match the reference calculations.

| Reference calculation       | Scheme                                   | Symmetry                                                 |
| --------------------------- | ---------------------------------------- | -------------------------------------------------------- |
| With spin–orbit coupling    | `native:soc`, `native` or `native:orbit` | Spins and positions rotate together                      |
| Without spin–orbit coupling | `native:nonsoc` or `native:exchange`     | All spins may rotate together independently of positions |

In zero external field, reversing all magnetic moments together leaves
the native-spin energy unchanged and reverses the magnetic forces.

Native models also accept `model.spin.allow_missing_label` set to `true`
to fill missing spin inputs with zero during training. Use it only when
zero moments describe those systems. It does not provide missing
magnetic force labels.

## Train and check a NiO frame

Set `loss.type` to `ener_spin`. The [weight schedule and energy
normalization](energy.md#loss) use the same conventions as an
energy model. Use `start_pref_*` and `limit_pref_*` with suffixes `e` for
energy, `fr` for atomic forces, `fm` for magnetic forces and `v` for
virial. Set both weights to zero for an unused term. The `mse` or `mae`
force terms average Cartesian components over the corresponding sites.
The magnetic term includes only magnetic atoms. For symmetric virial
labels see [the comparison convention](energy.md#symmetric-virial-labels).

Run from a fresh copy of `examples/` in the source tree.

```{include} ../../../examples/properties/spin/README.md
---
start-after: <!-- spin-native -->
end-before: <!-- /spin-native -->
---
```

This example uses native spin with DPA4C Nano. The test writes 32 atomic
force rows in `spin-native/check.fr.out` and 16 magnetic force rows in
`spin-native/check.fm.out`, one per nickel. Each row pairs the three
reference components with the three predictions.

To try virtual sites with SE-A, replace `native` with `virtual` in both
commands. The input `properties/spin/virtual.json` uses the same data and
a nickel displacement scale of 0.314 Å/$\mu_B$.

For [Python inference](../../inference/python.md), pass the moments as
`spin` to `DeepPot.eval`. For ordinary frame outputs, the return order is
energy, force, virial, magnetic force and magnetic mask. The last two arrays
have shapes `(nframes, natoms, 3)` and `(nframes, natoms, 1)`. Use the mask
to select magnetic rows when comparing to the test detail file.

## Frame charge and spin multiplicity

DPA-3, DPA4 and DPA4C can also condition a frame on its total charge and
spin multiplicity. This pair describes a single electronic state for the
whole frame. It supplies no local spin directions.

Enable `model.descriptor.add_chg_spin_ebd`. Store `[charge, multiplicity]`
in `set.*/charge_spin.npy` with shape `(nframes, 2)`, or as the two-element
`charge_spin` array of each [LMDB frame](../../data/system.md). For total
spin $S$, the physical multiplicity is $2S+1$ and starts at 1. The embedding
accepts integer charges from −100 to 99 and multiplicity indices from 0
to 99. For example, `[-1, 3]` is a triplet with charge $-1$ in units of
the elementary charge. Set `model.descriptor.default_chg_spin` to the
state to use when this field is missing, such as `[0, 1]` for a neutral
singlet. Supply the same state during inference.
