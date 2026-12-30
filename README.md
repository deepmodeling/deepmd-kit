[<picture><source media="(prefers-color-scheme: dark)" srcset="./doc/_static/logo-dark.svg"><img alt="DeePMD-kit" src="./doc/_static/logo.svg"></picture>](./doc/logo.md)

# DeePMD-kit

DeePMD-kit learns interatomic potentials from reference calculations.
Use a trained potential to predict energies, forces and virials in Python
or to run molecular dynamics in LAMMPS. You can also train models for
magnetic systems, electronic properties and tensor observables.

[Documentation][docs] · [Examples](./examples) · [Releases](https://github.com/deepmodeling/deepmd-kit/releases) · [Discussions](https://github.com/deepmodeling/deepmd-kit/discussions)

## Install

Install a released wheel in a fresh Python environment.
The standard package includes the dependencies for training and inference.

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
dp --version
```

To use this checkout, run `python -m pip install .` from the repository
root with a C++ compiler available. See the [installation guide][install]
for GPU builds and simulation software.

## Check an existing potential

For a single-task energy checkpoint named `model.pt` and a labeled
[DeePMD system][data] in `data/`, inspect the element order and evaluate
the first frame.

```bash
dp show model.pt type-map
dp test -m model.pt -s data -n 1
```

Check that the atom types match the reported elements. Compare the energy
and force errors on independent frames before using the potential.
See [pretrained models][pretrained] for task selection and
[fine-tuning][finetune] for adapting the weights to new data.

## Train a water potential

Start in a writable directory without a `water/` subdirectory. The
[example](./examples/quickstart) comes with the package and runs
offline.

```bash
dp skills example water
cd water
export DEVICE=cpu
dp train quickstart/dpa4c.json
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

The DPA4C Nano example saves a checkpoint at each of two steps. On a CPU,
the first frame gives a root mean square error of about
0.29 eV per atom in energy and 0.89 eV/Å in force components. This checks
the installation. Two training frames cannot establish simulation accuracy.

Follow the [water tutorial][water] to resume from step 1, freeze the model
and compare predictions in [Python] and [LAMMPS].
For your own dataset, [choose a model][models], [train it][train] and
[measure its errors][test] on held-out structures.

## Cite and contribute

Use the [citation guide][credits] and [BibTeX records](./CITATIONS.bib)
to cite the software and methods used. See the [project guidelines](./AGENTS.md)
and [contributing guide](./CONTRIBUTING.md) for development and testing.
DeePMD-kit is distributed under the
[GNU Lesser General Public License v3.0 or later](./LICENSE).

[credits]: https://docs.deepmodeling.com/projects/deepmd/en/latest/credits.html
[data]: https://docs.deepmodeling.com/projects/deepmd/en/latest/data/system.html
[docs]: https://docs.deepmodeling.com/projects/deepmd/en/latest/
[finetune]: https://docs.deepmodeling.com/projects/deepmd/en/latest/train/finetuning.html
[install]: https://docs.deepmodeling.com/projects/deepmd/en/latest/install/index.html
[lammps]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/lammps-command.html
[models]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/index.html
[pretrained]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/selection/pretrained.html
[python]: https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/python.html
[test]: https://docs.deepmodeling.com/projects/deepmd/en/latest/test/test.html
[train]: https://docs.deepmodeling.com/projects/deepmd/en/latest/train/index.html
[water]: https://docs.deepmodeling.com/projects/deepmd/en/latest/getting-started/quick_start.html
