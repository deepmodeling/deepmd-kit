---
name: deepmd-simulation
description: Check energy, forces and stress, label trajectories or run dynamics with ASE, dpdata, NVALCHEMI, i-PI, or the C and C++ SDK.
---

# Check a potential in a simulation client

Start in `water/` with the DPA4C Nano checkpoint `model.ckpt-2.pt`.
For CPU deployment, follow “Export and check both frames” in
`quickstart/README.md` to prepare `model.pt2`. Check the declared
entry, device and required inputs for your client before running.
Use `dp skills read deepmd-install` for installation requirements.

The SDK clients evaluate a single three-atom molecule. The LAMMPS and
i-PI inputs use the first 192-atom water frame. Compare each with Python
on the corresponding structure.

If you need the example, start in a new working directory.

```sh
dp skills example water &&
cd water &&
cat quickstart/README.md
```

| Goal                                               | Read offline                                               |
| -------------------------------------------------- | ---------------------------------------------------------- |
| Single points, relaxation and dynamics with ASE    | `dp skills read deepmd-simulation references/ase.md`       |
| Label a trajectory with dpdata                     | `dp skills read deepmd-simulation references/dpdata.md`    |
| Batch systems with NVALCHEMI                       | `dp skills read deepmd-simulation references/nvalchemi.md` |
| Supply predictions to i-PI                         | `dp skills read deepmd-simulation references/ipi.md`       |
| Build C and C++ clients                            | `dp skills read deepmd-simulation references/sdk.md`       |
| Load LAMMPS styles and check forces, units and MPI | `dp skills read deepmd-lammps`                             |

The C and C++ examples use one molecule in a periodic 10 Å cube.
The other clients use the 192-atom water cell. Compare predictions on
the same geometry and with the same model conditions. ASE and NVALCHEMI
report tensile-positive stress in eV/Å³. Use the negative symmetric
virial divided by volume to check the sign.

Before dynamics on your own systems, verify the atom order, type map,
device and any additional inputs. Measure prediction errors on independent
data with `dp skills read deepmd-predict references/held-out-evaluation.md`.
