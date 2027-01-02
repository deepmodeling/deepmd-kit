# Condition DPA4C on electronic temperature

Run from `examples/`. Each system in `datasets/electronic_temperature`
contains 300 periodic frames of 54 atoms. Neither system has
`type_map.raw`, so keep `model.type_map` set to `["Be"]` for type 0.
The extra input is the electronic temperature expressed as the
thermal energy `k_B T_e` in eV. The two systems use 0.25852028 eV (3000 K)
and 0.68938740 eV (8000 K).

## Supply one value per frame

[The frame input](frame.json) sets `numb_fparam` to 1 and reads
`fparam.npy` from each set. Each file stores 100 scalars, one per frame.
Test all three sets after two training steps.

```sh
export DEVICE=cpu
dp train training/parameters/frame.json -o frame.out.json &&
dp test -m frame/model.ckpt-2.pt -s datasets/electronic_temperature/e3000_i2000 -d frame
```

Check `frame.e.out` for 300 pairs of reference and predicted total
energies in eV. This check uses training data.

## Supply one value per atom

[The atomic input](atomic.json) sets `numb_aparam` to 1. Each row of
`aparam.npy` contains 54 values in coordinate order. The electronic
temperature here is uniform across each frame.

```sh
dp train training/parameters/atomic.json -o atomic.out.json &&
dp test -m atomic/model.ckpt-2.pt -s datasets/electronic_temperature/e8000_i2000 -d atom
```

Check `atomic.out` for step 2 and `atom.f.out` for 16,200 force vectors
in eV/Å, 54 per frame.

## Set the frame value in LAMMPS

Use the frame checkpoint, a C++ compiler and LAMMPS with the DeePMD pair
style. Run a static calculation on the CPU. The input enables an atom
map so the model can identify periodic images of local atoms.

```sh
export DEVICE=cpu
dp freeze -c frame/model.ckpt-2.pt -o frame.pt2 &&
lmp -log frame/log.lammps -in deployment/lammps/electronic_temperature/fparam.in
```

[The LAMMPS input](../../deployment/lammps/electronic_temperature/fparam.in) supplies
`fparam 0.25852028` for the first frame of `e3000_i2000`. With `units metal`,
step 0 in `frame/log.lammps` should report 54 atoms and a `PotEng` close to
the prediction for frame 0 in `frame.e.out` (about −160.39 eV on the CPU). To check
the temperature dependence, set `fparam` to `0.68938740` in a copy of the
input and repeat the calculation with a separate log. At the same
coordinates, expect about −161.06 eV.

The unit mass is a placeholder for this static check. Use verified masses
and a validated potential for dynamics.
