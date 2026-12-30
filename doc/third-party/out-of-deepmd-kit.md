# Find an externally maintained interface

The projects below distribute their own interfaces. Check the host's
supported DeePMD-kit releases, accepted model formats and device requirements
before choosing a build. In particular, confirm support for a [frozen
`.pt2` model](../freeze/freeze.md) before preparing a production simulation.
Compare one structure with [Python](../inference/python.md) using the same
periodic cell, element assignments and interaction terms.

## Third-party GROMACS interface to DeePMD-kit

The [GROMACS NNPot integration](https://github.com/HuXioAn/gromacs/tree/deepmd-oneModel)
is maintained in a separate GROMACS fork. Use its build instructions. In
a hybrid simulation, check which atom groups receive the learned interaction
and which terms the classical force field still supplies. The
[method and examples](https://arxiv.org/abs/2602.02234) describe a
protein in water.

## Amber interface to DeePMD-kit

The York Lab at Rutgers University developed the [DPRc](../model/interactions/dprc.md)
correction and the `sander` interface {cite:p}`Zeng_JChemTheoryComput_2021_v17_p6993`.
Check the [Amber manuals](https://ambermd.org/Manuals.php) for `&dprc`
and the [AmberDPRc examples](https://gitlab.com/RutgersLBSR/AmberDPRc/)
for input files. [DP-Amber](https://github.com/njzjz/dpamber/) converts
Amber trajectories to DPRc training data.

## Other simulation packages

| Host   | Where to check the integration                                                                                           |
| ------ | ------------------------------------------------------------------------------------------------------------------------ |
| OpenMM | [Huang Lab plugin](https://github.com/JingHuangLab/openmm_deepmd_plugin) from Westlake University                        |
| CP2K   | [Machine learning potentials in the CP2K manual](https://manual.cp2k.org/trunk/methods/machine_learning/deepmd.html)     |
| ABACUS | [Building ABACUS with DeePMD-kit](https://abacus.deepmodeling.com/en/latest/advanced/install.html#build-with-deepmd-kit) |

## DP-GEN

[DP-GEN](https://github.com/deepmodeling/dpgen) coordinates model training,
exploration and reference calculations {cite:p}`Zhang_ComputPhysCommun_2020_v253_p107206`.
Check the `dp` command on each execution host and verify the
[model deviation output](lammps-command.md#monitor-model-deviation)
before setting selection thresholds.

## Other modeling tools

[DeePMD-GNN](https://gitlab.com/RutgersLBSR/deepmd-gnn) provides a plugin
for graph models such as MACE and NequIP. The
[MLatom interface](https://aitomistic.com/mlatom/_modules/mlatom/interfaces/dpmd_interface.html)
invokes the DeePMD-kit command line. Check each project's installation and
model requirements independently.
