[<picture><source media="(prefers-color-scheme: dark)" srcset="./doc/_static/logo-dark.svg"><img alt="DeePMD-kit" src="./doc/_static/logo.svg"></picture>](./doc/logo.md)

# DeePMD-kit

DeePMD-kit learns interatomic potentials from reference calculations.
Use a trained potential to predict energies, forces and virials in Python
or to run molecular dynamics in LAMMPS. You can also train models for
magnetic systems, electronic properties and tensor observables.

[Documentation][docs] · [Examples](./examples) · [Releases](https://github.com/deepmodeling/deepmd-kit/releases) · [Discussions](https://github.com/deepmodeling/deepmd-kit/discussions)

## Install

Use Python 3.13 or later with PyTorch 2.13.x or 2.14.x. For a released
wheel, start with a fresh Python 3.13 environment. Pip installs the
PyTorch version that matches the wheel.

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5'
dp --version
```

If no 4.x wheel matches your platform, [build from source][install] with
a C++ compiler. Run `python -m pip install .` from the repository root.
For a local wheel or an offline installation, use the
[installation guide](skills/deepmd-install/SKILL.md).
After installation, run `dp skills list` for offline guides or
`dp COMMAND --help` for options. Without a model or data, start with the
[water example](#train-a-water-potential).

## Check an existing potential

Use a [single-task energy checkpoint](doc/troubleshooting/model-compatibility.md)
named `model.pt`. This example evaluates the first frame of a labeled
[NumPy system][data] in `data/`. Check the element order first.

```bash
dp show model.pt type-map
```

For NumPy data, every name in `type_map.raw` must appear in the model's
type map. The order may differ. Without `type_map.raw`, check that the
nonnegative indices follow the model's element order. Read `type.raw` for
fixed types or `real_atom_types.npy` in each set for mixed types.

```bash
dp test -m model.pt -s data -n 1
```

Compare energy and force errors on independent frames before using the potential.
See [pretrained models][pretrained] for task selection and
[fine-tuning][finetune] for adapting the weights to new data.

## Train a water potential

Start in a writable directory without a `water/` subdirectory. The
[example](./examples/quickstart) comes with the package and runs
offline.

```bash
dp skills example water &&
cd water &&
export DEVICE=cpu &&
dp train quickstart/dpa4c.json &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1
```

After two DPA4C Nano updates, expect one 192-atom frame in the test
report. Compare `Energy RMSE/Natoms` and `Force RMSE`
with the [CPU results](examples/quickstart/README.md#check-the-checkpoint)
in `water/quickstart/README.md`. This frame belongs to the training set.

Stay in `water/` to follow the [water tutorial][water] on restarting,
predicting in [Python], freezing the model and comparing predictions
in Python and [LAMMPS].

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
