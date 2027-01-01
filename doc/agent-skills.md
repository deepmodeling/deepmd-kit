# Find a workflow online or offline

The operating guides and
[worked examples](/examples/README.md) cover common DeePMD-kit tasks.
Use the installed guides for instructions matching your version.
You can read them directly or have an agent read them via
[Agent Skills](https://agentskills.io/what-are-skills).

## Find a guide

```bash
dp skills list
dp skills read deepmd-train
dp skills read deepmd-predict references/model-artifacts.md
```

The last argument selects a text file relative to the named guide.
Without it, `read` prints the guide's `SKILL.md`. Reading a guide leaves
the environment and agent configuration unchanged.

| Task                                                                         | Guide                                                     |
| ---------------------------------------------------------------------------- | --------------------------------------------------------- |
| Install and check the package, device and libraries                          | [`deepmd-install`](/skills/deepmd-install/SKILL.md)       |
| Prepare data, units and molecular charge and multiplicity                    | [`deepmd-data`](/skills/deepmd-data/SKILL.md)             |
| Set a preset, descriptor, energy reference, spin, long-range term or Hessian | [`deepmd-model`](/skills/deepmd-model/SKILL.md)           |
| Train, distribute work and resume from checkpoints                           | [`deepmd-train`](/skills/deepmd-train/SKILL.md)           |
| Adapt weights, transfer elements and select task heads                       | [`deepmd-finetune`](/skills/deepmd-finetune/SKILL.md)     |
| Train property, tensor and electronic models or use DPA-ADAPT                | [`deepmd-properties`](/skills/deepmd-properties/SKILL.md) |
| Predict, evaluate, extract features and compare models                       | [`deepmd-predict`](/skills/deepmd-predict/SKILL.md)       |
| Freeze and compress for a target device                                      | [`deepmd-freeze`](/skills/deepmd-freeze/SKILL.md)         |
| Load the LAMMPS plugin, check units and run dynamics                         | [`deepmd-lammps`](/skills/deepmd-lammps/SKILL.md)         |
| Use ASE, dpdata, NVALCHEMI, native clients or i-PI                           | [`deepmd-simulation`](/skills/deepmd-simulation/SKILL.md) |

Each guide lists its detailed topics with commands to read them. For
example, to prepare isolated molecules or check an exported GPU model, run

```bash
dp skills read deepmd-data references/molecules.md
dp skills read deepmd-freeze references/gpu.md
```

## Try the water workflow

From a writable directory, copy the DPA4C and DPA4.5 Nano training
inputs, shared periodic frames and the LAMMPS, native and i-PI
examples.

```bash
dp skills example water
```

This creates `./water` and stops if that path already exists. The copy is
independent of the installation. Use `water/quickstart/README.md` to run
the example yourself, or give an agent this task.

> Read the installed `deepmd-train` guide. In the fresh `water/` directory
> I just copied, train DPA4C Nano for two steps on the CPU. Test both
> training frames and use `quickstart/check_predictions.py` to check
> the predictions and errors. Stop if the commands fail or the counts
> differ from two energies and 1,152 force components. Report the files,
> completed steps and errors with units.

Follow the {doc}`water example </examples/quickstart/README>` to replay an update in a separate
output directory or compare an export with the source checkpoint. Assess predictive
accuracy on independent data.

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
