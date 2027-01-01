# DeePMD-kit

DeePMD-kit learns atomistic models from labeled structures and uses them
to predict energies, forces and other observables. Start with the user
workflow unless the task involves developing or reviewing the project.

Protect credentials, original data, checkpoints and other contributors'
work. Preserve unrelated work. Write to separate files unless replacement
is authorized, and check output paths before starting a run. Clean up
your own temporary files and services. Keep diagnosis and review
read-only unless changes are requested. Obtain permission before changing
scope or public behavior, taking destructive actions, modifying shared
systems or sending messages. Run formatters, commit, rewrite history,
push or publish only when asked.

## Use DeePMD-kit

Start here to run or diagnose a calculation. Before installation, open the
[installation guide](skills/deepmd-install/SKILL.md). In a checkout,
[skills/](skills/) contains the operating manual.

Use the same `dp` that runs the calculation to find the matching manual
offline. Read only the pages for your task. For example, these commands
locate the instructions for resuming training.

```sh
dp --version
dp skills list
dp skills read deepmd-train
dp skills read deepmd-train references/restart.md
```

Check the working directory, inputs and output paths against the guide.
For a restart, verify the checkpoint type, data identity and remaining
budget. If a prerequisite fails, stop and identify the affected input.
Keep the originals and diagnostics. Report the task and rank on failure,
the batches consumed and updates completed, output locations and any
unverified results.

## Develop DeePMD-kit

Before changing code, tests or documentation, preparing a pull request
or reviewing one, read and follow all three project standards.

- [Project goals](.agents/skills/project-goals/SKILL.md) define what users can rely on.
- [Design principles](.agents/skills/design-principles/SKILL.md) guide decisions about ownership and tradeoffs.
- [Empirical research](.agents/skills/empirical-research/SKILL.md) explains how to test a claim and establish its limits.

Use [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and submission.
Consult the [model](doc/development/create-a-model.md),
[native build](doc/development/cmake.md) and [CI](doc/development/cicd.md)
guides as needed.
