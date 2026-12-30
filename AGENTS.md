# Developing DeePMD-kit

Scientists use DeePMD-kit to learn molecular models from labeled atomic
configurations. A model relates geometry, atom types and physical conditions
to observables such as energy and forces. Training adjusts its parameters.
Users can resume training from a checkpoint, evaluate the model directly
or freeze it for deployment in a simulator.

Before developing a change, preparing a pull request or reviewing one,
read all three repository standards in full.

1. [Design principles](.agents/skills/design-principles/SKILL.md) — Who owns the behavior and what should be shared?
1. [Project goals](.agents/skills/project-goals/SKILL.md) — Which results must survive and which failures matter?
1. [Empirical research](.agents/skills/empirical-research/SKILL.md) — What evidence distinguishes the alternatives?

Apply the checks relevant to the task. Use [CONTRIBUTING.md](CONTRIBUTING.md)
for setup and submission and the [model development guide](doc/development/create-a-model.md)
for component examples. The [user skills](skills/) cover scientific workflows.

## Scope and workspace

- Inspect existing changes and preserve other contributors' work. Keep
  diagnosis, design discussions and reviews read-only unless edits are
  requested. Confirm any material departure from the agreed approach or
  public contract. Routine edits need no separate design report.
- Check side effects before running tools. Protect credentials and original
  data. Use disposable copies and write transformed data to a separate
  destination unless replacement is authorized.
- Obtain explicit authorization for destructive actions, shared-system
  changes and external communication. Run formatters, commit, rewrite
  history, push or publish only when requested.
- Keep generated models, builds and probes in a scratch directory. Stop
  temporary services and remove your own disposable artifacts when finished.
  Preserve deliverables, review evidence, shared resources and anything of
  uncertain ownership.
