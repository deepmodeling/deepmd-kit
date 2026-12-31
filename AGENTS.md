# DeePMD-kit

DeePMD-kit learns atomistic models from labeled structures and uses them
to predict energies, forces and other observables. Start with the user
workflow unless the task involves developing or reviewing the project.

Protect credentials, original data and other contributors' work. Write
to separate files unless replacement is authorized. Clean up your own
temporary files and services. Keep diagnosis and review read-only unless
changes are requested. Obtain permission before changing scope or public
behavior, taking destructive actions, modifying shared systems or sending
messages. Run formatters, commit, rewrite history, push or publish only
when asked.

## Use DeePMD-kit

Read only the guides for your task. Before installation, open the
[installation and troubleshooting guide](skills/deepmd-install/SKILL.md)
directly. Once installed, use the same `dp` that runs the calculation to
find and read the matching guides offline. These commands locate the
instructions for resuming training.

```bash
dp skills list
dp skills read deepmd-train
dp skills read deepmd-train references/restart.md
```

The links below open the guides in this checkout. For an installed
package, pass the linked directory name to `dp skills read`.

- [Prepare data](skills/deepmd-data/SKILL.md) and [choose a model](skills/deepmd-model/SKILL.md).
- [Edit training inputs, train or resume](skills/deepmd-train/SKILL.md) or [fine-tune on new data](skills/deepmd-finetune/SKILL.md).
- Configure [long-range interactions, spin or energy derivatives](skills/deepmd-interactions/SKILL.md) or [tensor, property and electronic outputs](skills/deepmd-properties/SKILL.md).
- [Write a prediction script, evaluate a model or extract features](skills/deepmd-python-inference/SKILL.md).
- [Compress or freeze for a CPU or GPU](skills/deepmd-freeze/SKILL.md), then [run LAMMPS](skills/lammps-deepmd/SKILL.md) or [use ASE and other clients](skills/deepmd-simulation/SKILL.md).

For a suspected defect, check the environment, input and model and reproduce
the result first. Diagnosing a plugin load failure belongs here. Fixing
the plugin implementation requires the development steps below.

## Develop DeePMD-kit

Before changing project code, tests or documentation, preparing a pull
request or reviewing one, read all three standards in full.

1. [Design principles](.agents/skills/design-principles/SKILL.md) guide decisions about responsibilities, interfaces and tradeoffs.
1. [Project goals](.agents/skills/project-goals/SKILL.md) define the results users can rely on.
1. [Empirical research](.agents/skills/empirical-research/SKILL.md) explains how to test a claim and establish its limits.

Use [CONTRIBUTING.md](CONTRIBUTING.md) for setup, testing and submission.
Consult the [model](doc/development/create-a-model.md),
[native build](doc/development/cmake.md) and [CI](doc/development/cicd.md)
guides as needed.
