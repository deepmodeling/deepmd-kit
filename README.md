[<picture><source media="(prefers-color-scheme: dark)" srcset="./doc/_static/logo-dark.svg"><source media="(prefers-color-scheme: light)" srcset="./doc/_static/logo.svg"><img alt="DeePMD-kit logo" src="./doc/_static/logo.svg"></picture>][logo-guide]

# DeePMD-kit

**Start from a pretrained Deep Potential model, fine-tune it for your system,
and deploy it at simulation scale.**

[![GitHub release](https://img.shields.io/github/v/release/deepmodeling/deepmd-kit)][releases]
[![offline packages](https://img.shields.io/github/downloads/deepmodeling/deepmd-kit/total?label=offline%20packages)][releases]
[![conda-forge](https://img.shields.io/conda/dn/conda-forge/deepmd-kit?color=red&label=conda-forge&logo=conda-forge)](https://anaconda.org/conda-forge/deepmd-kit)
[![pip install](https://img.shields.io/pypi/dm/deepmd-kit?label=pip%20install)](https://pypi.org/project/deepmd-kit/)
[![docker pull](https://img.shields.io/docker/pulls/deepmodeling/deepmd-kit)](https://hub.docker.com/r/deepmodeling/deepmd-kit)
[![Documentation Status](https://readthedocs.org/projects/deepmd/badge/)][documentation]
[![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-00a98f)](./LICENSE)

[**Pretrained models**][pretrained] · [**Fine-tuning**][finetune] ·
[**Documentation**][documentation] · [**Quick start**][quick-start] ·
[**Model guide**][model-guide] · [**Tutorials**][tutorials] ·
[**Examples**](./examples) · [**Releases**][releases]

DeePMD-kit turns quantum-mechanical reference data into fast, scalable
interatomic potentials. Use it across molecular and materials science—from
finite molecules and covalent systems to periodic solids and metals—and scale
from laptop fine-tuning to distributed training and MPI-parallel molecular
dynamics.

<p align="center">
  <img alt="DPA4 model family Pareto frontier for Matbench Discovery CPS and saturated inference throughput" src="./doc/_static/dpa4-cps-throughput.webp" width="1080">
</p>

<p align="center"><em>The DPA4 model family traces a Pareto frontier across Matbench Discovery CPS and saturated inference throughput.</em></p>

## Install and run

DeePMD-kit 4 uses PyTorch for training, inference and export. Install the
Python interface in an isolated environment with Python 3.10 or newer.

```bash
python -m pip install 'deepmd-kit[torch]>=4,<5'
dp --version
dp -h
```

For an unreleased checkout, install from the repository root with
`python -m pip install '.[torch]'`. See the [installation guide][installation]
for GPU builds, native applications, LAMMPS and i-PI.
The [NumPy reference implementation](./doc/install/install-from-source.md#numpy-reference)
can run independently of PyTorch.

### Train a model from scratch

Prepare training and validation systems in DeePMD's NumPy format or convert
structures and trajectories with [dpdata][data]. To try the water example,
run these commands in a fresh checkout with the matching DeePMD-kit version.

```bash
cd examples/water/dpa4/lmp
dp train input.json
dp test -m model.ckpt.pt -s ../../data/data_3
dp freeze -c model.ckpt.pt -o model.pt2
```

The compact example runs for 500 steps to check deployment. For a longer
run, use the [full water training input](./examples/water/dpa4/input.json).
Keep the training checkpoint for restart or fine-tuning. Use the compiled
`.pt2` file on a compatible target system. See [testing],
[freezing][freeze] and [model compression][compression] for deployment details.

Other examples include [DPA4C water training](./examples/water/dpa4c/input.json),
[DPA4 multi-task training](./examples/water/dpa4/input_multitask.json) and
[DPA-ADAPT property prediction](./examples/dpa_adapt/README.md).
The [quick-start notebook][quick-start] walks through an entire calculation.

### Fine-tune a pretrained model

Use a [compatible checkpoint][pretrained] and its model configuration.
DeePMD-kit 4 reads existing `pt_expt` training checkpoints directly.
Check the [model format](./doc/troubleshooting/model-compatability.md)
and [inspect the stored tasks](./doc/model/show-model-info.md#json-output)
with `dp show model.pt --json` before transferring weights.

Prepare `input_finetune.json` with the target systems, validation data and
learning rate. For a single-task checkpoint, run the following command in
a new training directory.

```bash
dp train input_finetune.json --finetune /path/to/model.pt
```

See the [fine-tuning guide][finetune] for adapting model weights and selecting
a task from a multi-task checkpoint. [DPA-ADAPT] reuses learned representations
for downstream property prediction. You can also evaluate a checkpoint
directly in Python.

```python
from deepmd.infer import DeepPot

potential = DeepPot("/path/to/model.pt")
```

## 🧠 Choose a model family

[DPA4] uses equivariant message passing. [DPA4C] offers compact one- and
two-block presets with compressed CUDA inference in `float32`. Both families
use every eligible neighbor within the cutoff and support optional
[short-range repulsion](./doc/model/dpa4.md#zone-bridging).
The [model guide][model-guide] covers physical targets, precision, compression
and deployment constraints.

<p align="center">
  <img alt="DPA4 and DPA4C energy and force accuracy versus saturated throughput" src="./doc/_static/dpa4-performance.webp" width="1200">
</p>

<p align="center"><em>For energy/force potentials, DPA4 and DPA4C span accuracy–throughput trade-offs for different deployment budgets.</em></p>

## 🔬 Go beyond conventional force fields

| Goal                                   | DeePMD-kit capabilities                                                                                            |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **Potential-energy surfaces**          | Energy, atomic forces, virials, Hessians, hybrid descriptors, pair tables, and linear model combinations           |
| **Magnetic systems**                   | Spin-aware descriptors, atomic and magnetic forces, and spin-capable molecular dynamics                            |
| **Electronic and response properties** | Dipoles, polarizabilities, density of states, atomic electron populations, grid densities and custom properties    |
| **Long- and short-range physics**      | Learned long-range interactions, DPRc range correction for QM/MM and analytical ZBL bridging                       |
| **Representation learning**            | Per-atom descriptors, fitting-network features, structural embeddings, clustering, and downstream auxiliary models |

Explore the complete set of [models and physical targets][model-guide] in the
web documentation.

## 🔌 Deploy into the scientific ecosystem

### Inference interfaces

- [Python][python-inference]
- [C and C++][native-inference]
- [Node.js][node-inference]
- [Model embedding export][embeddings]

### Simulation and workflow integrations

- [LAMMPS], [i-PI][ipi], [ASE] and [nvalchemi]
- Ecosystem integrations for OpenMM, Amber, CP2K, GROMACS, ABACUS, DP-GEN, and
  MLatom

See the [integration hub][integrations] for maintained interfaces, third-party
projects, supported scope, and installation guidance.

The native C and C++ interfaces load the PyTorch runtime dynamically.
Applications can link against the C library without importing PyTorch or
including its headers. See the [SDK build instructions](./doc/install/install-from-source.md#install-deepmd-kits-c-interface).

> [!NOTE]
> Working with an AI coding or scientific agent? Start with
> [Install with an AI agent][agent-install], or browse the
> [official Agent Skills][agent-skills] for model selection, training,
> fine-tuning, Python inference, and LAMMPS workflows. With DeePMD-kit
> installed, use `dp skills list` and `dp skills read deepmd-train` to
> read the matching guides offline.
>
> ```bash
> npx -y skills add https://github.com/deepmodeling/deepmd-kit/tree/master/skills \
>     --skill deepmd-install -y
> ```
>
> If direct GitHub access fails, clone the official Gitee mirror and install
> from the local checkout:
>
> ```bash
> git clone --depth 1 \
>     https://gitee.com/deepmodeling/deepmd-kit.git \
>     deepmd-kit-skill-source
> npx -y skills add ./deepmd-kit-skill-source/skills \
>     --skill deepmd-install -y
> ```

## 📚 Documentation and community

- Read the [full web documentation][documentation].
- Follow hands-on material in the [DeepModeling tutorials][tutorials].
- Browse [examples](./examples) for training, inference, and integrations.
- Ask questions in [GitHub Discussions](https://github.com/deepmodeling/deepmd-kit/discussions/new?category=q-a) or [report an issue](https://github.com/deepmodeling/deepmd-kit/issues/new/choose).
- Join development through the [contributing guide](./CONTRIBUTING.md).
  See the [developer guides](./AGENTS.md) for code locations, descriptor
  examples and gradient checks.

## Citation

If DeePMD-kit contributes to published work, cite the general software paper
that matches the version used and the method-specific papers listed in
[CITATIONS.bib](./CITATIONS.bib):

- Wang et al., “DeePMD-kit: A deep learning package for many-body potential
  energy representation and molecular dynamics,” *Computer Physics
  Communications* 228 (2018), 178–184 (describes the initial version).
  [![doi:10.1016/j.cpc.2018.03.016](https://img.shields.io/badge/DOI-10.1016%2Fj.cpc.2018.03.016-blue)](https://doi.org/10.1016/j.cpc.2018.03.016)
  [![Citations](https://citations.njzjz.win/10.1016/j.cpc.2018.03.016)](https://badge.dimensions.ai/details/doi/10.1016/j.cpc.2018.03.016)
- Zeng et al., “DeePMD-kit v2: A software package for Deep Potential models,”
  *The Journal of Chemical Physics* 159 (2023), 054801 (covers features until
  v2.2.3).
  [![doi:10.1063/5.0155600](https://img.shields.io/badge/DOI-10.1063%2F5.0155600-blue)](https://doi.org/10.1063/5.0155600)
  [![Citations](https://citations.njzjz.win/10.1063/5.0155600)](https://badge.dimensions.ai/details/doi/10.1063/5.0155600)
- Zeng et al., “DeePMD-kit v3: A Multiple-Backend Framework for Machine
  Learning Potentials,” *Journal of Chemical Theory and Computation* 21
  (2025), 4375–4385 (covers features until v3.0).
  [![doi:10.1021/acs.jctc.5c00340](https://img.shields.io/badge/DOI-10.1021%2Facs.jctc.5c00340-blue)](https://doi.org/10.1021/acs.jctc.5c00340)
  [![Citations](https://citations.njzjz.win/10.1021/acs.jctc.5c00340)](https://badge.dimensions.ai/details/doi/10.1021/acs.jctc.5c00340)

## License

DeePMD-kit is licensed under the
[GNU Lesser General Public License v3.0 or later](./LICENSE).

[agent-install]: https://docs.deepmodeling.com/projects/deepmd/en/latest/install/install-with-agent.html
[agent-skills]: https://docs.deepmodeling.com/projects/deepmd/en/latest/agent-skills.html
[ase]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/ase.html
[compression]: https://docs.deepmodeling.com/projects/deepmd/en/latest/freeze/compress.html
[data]: https://docs.deepmodeling.com/projects/deepmd/en/latest/data/dpdata.html
[documentation]: https://docs.deepmodeling.com/projects/deepmd/en/latest/
[dpa-adapt]: https://docs.deepmodeling.com/projects/deepmd/en/latest/dpa_adapt/overview.html
[dpa4]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4.html
[dpa4c]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa4c.html
[embeddings]: https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/embedding.html
[finetune]: https://docs.deepmodeling.com/projects/deepmd/en/latest/train/finetuning.html
[freeze]: https://docs.deepmodeling.com/projects/deepmd/en/latest/freeze/freeze.html
[installation]: https://docs.deepmodeling.com/projects/deepmd/en/latest/install/easy-install.html
[integrations]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/index.html
[ipi]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/ipi.html
[lammps]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/lammps-command.html
[logo-guide]: https://docs.deepmodeling.com/projects/deepmd/en/latest/logo.html
[model-guide]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/index.html
[native-inference]: https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/cxx.html
[node-inference]: https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/nodejs.html
[nvalchemi]: https://docs.deepmodeling.com/projects/deepmd/en/latest/third-party/nvalchemi.html
[pretrained]: https://docs.deepmodeling.com/projects/deepmd/en/latest/model/pretrained.html
[python-inference]: https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/python.html
[quick-start]: https://docs.deepmodeling.com/projects/deepmd/en/latest/getting-started/quick_start.html
[releases]: https://github.com/deepmodeling/deepmd-kit/releases
[testing]: https://docs.deepmodeling.com/projects/deepmd/en/latest/test/test.html
[tutorials]: https://tutorials.deepmodeling.com/
