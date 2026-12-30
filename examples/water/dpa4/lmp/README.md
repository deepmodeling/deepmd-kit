# DPA4 water simulation in LAMMPS

This example trains a compact DPA4 model for 500 HybridMuon steps on the
bundled water data. The resulting model is intended for a deployment check.
Validate a fully trained model before using it for production simulations.

From this directory, train and freeze on the device type that will run
LAMMPS. The `.pt2` archive depends on the target device and libtorch version.

```sh
dp train input.json --skip-neighbor-stat
dp freeze -c model.ckpt.pt -o frozen_model.pt2
lmp -in in.lammps
```

`in.lammps` runs 20 NVT steps at 330 K in the 192-atom cell in `water.lmp`.
Check that the reported energy, temperature and pressure remain finite.

- `pair_coeff * * O H` maps atom types 1 and 2 to oxygen and hydrogen.
- `atom_modify map yes` lets the model identify the local atoms corresponding
  to periodic images.
