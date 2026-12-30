# Run a workflow with an agent

The installed package includes [Agent Skills](https://agentskills.io/what-are-skills)
for common DeePMD-kit tasks. Ask an agent to read the guide from the same
installation that will run the calculation. Guides and the water example
are available offline.

## Find a guide

```bash
dp skills list
dp skills read deepmd-train
dp skills read deepmd-python-inference references/model-artifacts.md
```

The last argument selects a text file relative to the named guide.
Without it, `read` prints the guide's `SKILL.md`. Reading a guide leaves
the environment and agent configuration unchanged.

| Task                                                                 | Guide                     |
| -------------------------------------------------------------------- | ------------------------- |
| Install and check the package, device and libraries                  | `deepmd-install`          |
| Prepare data, units and molecular charge and multiplicity            | `deepmd-data`             |
| Select a preset, write a descriptor or assign isolated-atom energies | `deepmd-model`            |
| Train, distribute work and resume from checkpoints                   | `deepmd-train`            |
| Adapt weights, transfer elements and select task heads               | `deepmd-finetune`         |
| Configure long-range interactions, spins, Hessians and HVPs          | `deepmd-interactions`     |
| Train properties, tensors and electronic outputs                     | `deepmd-properties`       |
| Predict, evaluate, extract features and compare models               | `deepmd-python-inference` |
| Freeze and compress for a target device                              | `deepmd-freeze`           |
| Load a plugin, check units and run dynamics                          | `lammps-deepmd`           |
| Use ASE, dpdata, NVALCHEMI, native clients, Node.js or i-PI          | `deepmd-simulation`       |

Each guide lists its detailed topics with commands to read them. For
example, to prepare isolated molecules or check an exported GPU model, run

```bash
dp skills read deepmd-data references/molecules.md
dp skills read deepmd-freeze references/gpu.md
```

## Try the water workflow

From a writable directory, copy the DPA4C and DPA4.5 Nano training
inputs, shared periodic frames and the LAMMPS, native and i-PI examples.

```bash
dp skills example water
```

This creates `./water` and stops if that path already exists. The copy is
independent of the installation. Use `water/quickstart/README.md` to run the example
yourself, or give an agent this task.

> Read the installed deepmd-train guide. Use my existing water directory.
> Train DPA4C Nano for two steps on the CPU and replay step 2 from the
> first checkpoint.
> Follow the export guide and compare energy, forces and virial for the
> first frame before and after freezing. Report the files, completed steps
> and largest discrepancy for each quantity.

The expected outputs are two checkpoints and a compiled `model.pt2`.
The comparison checks the exported model on a training frame. Assess
predictive accuracy on separate data.

## Make guides discoverable

An agent with shell access can use `dp skills read` directly. For automatic
discovery, add the desired directories from a matching checkout's
`skills/` to the agent's skill directory, keeping each `SKILL.md` with its
references and assets. Follow the agent's instructions for reloading
skills. To set up DeePMD-kit from scratch, see
[Install with an agent](install/install-with-agent.md).

## Attribution

The workflows originated in
[Computational Chemistry Agent Skills](https://github.com/jinzhezenggroup/computational-chemistry-agent-skills).
Mingwei Ding, Chen Huang, Yibo Hu, Yifan Li, Zitian Lu, Xingtai Yu, Duo
Zhang, Wenxi Zhai, Tong Zhu, Qiangqiang Gu and Jinzhe Zeng describe
the project in [Automating Computational Chemistry Workflows via OpenClaw
and Domain-Specific Skills](https://doi.org/10.1021/acs.jctc.6c00622),
*Journal of Chemical Theory and Computation* (2026).
