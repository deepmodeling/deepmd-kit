# Fit atomic and magnetic forces in NiO

Run from `examples/`. Both inputs use the two training systems in
`datasets/nio/train` and the same validation frames. Only nickel carries
a magnetic moment. The `ener_spin` loss fits energy, atomic forces and
magnetic forces. The magnetic force is the negative gradient of the
energy with respect to the moment vector.

## Native spin

The [DPA4C Nano input](native.json) uses the moment vector directly and
specifies double precision to resolve small residual forces in symmetric cells.

```bash
dp train properties/spin/native.json -o spin-native.out.json
dp test -m spin-native/model.ckpt-2.pt -s datasets/nio/validation -n 1 -d spin-native/check
```

## Virtual sites

The [SE-A input](virtual.json) displaces a virtual site along each nickel
moment by 0.314 Å per μB. The dataset stores only the physical atoms.

```bash
dp train properties/spin/virtual.json -o spin-virtual.out.json
dp test -m spin-virtual/model.ckpt-2.pt -s datasets/nio/validation -n 1 -d spin-virtual/check
```

In `spin-native/` or `spin-virtual/`, check for 32 data rows in `check.fr.out`
and 16 nickel rows in `check.fm.out`. Each row contains three reference
components followed by three predictions.

To evaluate a different NiO cell, continue with the
[LAMMPS single-point examples](../../deployment/lammps/spin/README.md).
