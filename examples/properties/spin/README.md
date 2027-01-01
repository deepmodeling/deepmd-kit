# Fit atomic and magnetic forces in NiO

Run from `examples/`. Both inputs use the two training systems in
`datasets/nio/train` and the same validation frames. Only nickel carries
a magnetic moment. The `ener_spin` loss fits energy, atomic forces and
magnetic forces. The magnetic force is the negative gradient of the
energy with respect to the moment vector.

Keep frames with distinct magnetic moments when preparing data. For
example, frames 3 and 13 (zero-based) in `datasets/nio/train/0` have the
same positions and cell but different spins and energies.

## Native spin

The [DPA4C Nano input](native.json) uses the `native` scheme. The energy
is invariant under joint rotations of positions and magnetic moments.
For calculations without spin–orbit coupling, use `native:nonsoc`.
The example uses double precision to resolve small residual forces in
symmetric cells.

<!-- spin-native -->

```bash
dp train properties/spin/native.json -o spin-native.out.json &&
dp test -m spin-native/model.ckpt-2.pt -s datasets/nio/validation -n 1 -d spin-native/check
```

<!-- /spin-native -->

## Virtual sites

The [SE-A input](virtual.json) displaces a virtual site along each nickel
moment by 0.314 Å per μB. The dataset stores only the physical atoms.

```bash
dp train properties/spin/virtual.json -o spin-virtual.out.json &&
dp test -m spin-virtual/model.ckpt-2.pt -s datasets/nio/validation -n 1 -d spin-virtual/check
```

In `spin-native/` or `spin-virtual/`, `check.fr.out` gives the forces on
all 32 atoms in eV/Å. The 16 rows in `check.fm.out` give the magnetic
forces on nickel sites in eV/μB. Each row lists the reference x, y and z
components followed by the predictions in the same order.

To evaluate a different NiO cell, continue with the
[LAMMPS single-point examples](../../deployment/lammps/spin/README.md).
