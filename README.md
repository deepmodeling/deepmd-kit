[<picture><source media="(prefers-color-scheme: dark)" srcset="./doc/_static/logo-dark.svg"><img alt="DeePMD-kit" src="./doc/_static/logo.svg"></picture>](./doc/logo.md)

# DeePMD-kit

DeePMD-kit learns interatomic potentials from reference calculations.
Use a trained potential to predict energies, forces and virials in Python
or to run molecular dynamics in LAMMPS. You can also train models for
magnetic systems, electronic properties and tensor observables.

[Documentation][docs] · [Examples](./examples) · [Releases](https://github.com/deepmodeling/deepmd-kit/releases) · [Discussions](https://github.com/deepmodeling/deepmd-kit/discussions)

## Install

Use a fresh Python 3.13 environment. When a general-purpose 4.x wheel
is available for your platform, install it with PyTorch and dpdata by running

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit>=4,<5' &&
python -m pip check &&
dp --version &&
python -m deepmd --version &&
dp skills list
```

See the [installation guide](skills/deepmd-install/SKILL.md) for NVIDIA
packages, source builds and offline installation. Use `dp COMMAND --help`
to check command options. The online documentation follows the latest
development version. For instructions matching your installed version,
use `dp skills list` and `dp skills read deepmd-train`. Without a model or data, start with the
[water example](#train-a-water-potential).

## Check an existing potential

Use a [single-task energy checkpoint](doc/troubleshooting/model-compatibility.md)
named `model.pt` and a labeled [NPY or LMDB system][data] in `data/`.
Check the task, element mapping and input conditions before evaluating
all frames in their original order.

```bash
dp show model.pt --json &&
dp test -m model.pt -s data
```

Check the reported frame count. For NPY data with `type_map.raw`,
each element used in the data must occur in the model's type map.
Without that file, nonnegative indices must follow the model's element
order. Use `type.raw` for fixed types or `real_atom_types.npy` for
frame-dependent types.

For unlabeled structures, use [Python prediction][python]. Compare energy
and force errors on independent labeled frames before using the potential.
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
dp show model.ckpt-2.pt type-map &&
dp test -m model.ckpt-2.pt -s datasets/water/tiny -d details &&
python quickstart/check_predictions.py
```

After two DPA4C Nano updates, expect two training frames with 192
atoms each. The [example](examples/quickstart/README.md) compares
the predictions in the detail files with Python results and recomputes
the errors for two energies and 1,152 force components. The data have
no virial labels.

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
[lammps]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/lammps-command.html
[models]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/index.html
[pretrained]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/selection/pretrained.html
[python]: https://docs.deepmodeling.com/projects/deepmd/en/latest/skills/deepmd-predict/references/model-artifacts.html
[test]: https://docs.deepmodeling.com/projects/deepmd/en/latest/skills/deepmd-predict/references/held-out-evaluation.html
[train]: https://docs.deepmodeling.com/projects/deepmd/en/latest/train/index.html
[water]: https://docs.deepmodeling.com/projects/deepmd/en/latest/examples/quickstart/README.html
