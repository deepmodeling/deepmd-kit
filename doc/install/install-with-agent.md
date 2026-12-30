# Install with an AI agent

Give the agent your target platform, the environment it may change, the
device you intend to use and the interface you need. For example, ask it
to install DeePMD-kit in a fresh environment, train the bundled water
example on the CPU and report the checkpoint and one-frame test results.

Before installation, point the agent to
[`skills/deepmd-install/SKILL.md`](https://github.com/deepmodeling/deepmd-kit/blob/master/skills/deepmd-install/SKILL.md)
in the chosen checkout or release. The guide covers [Python](easy-install.md),
the [native SDK](install-from-source.md) and [LAMMPS](install-lammps.md).
For an existing installation, read the bundled guide offline.

```bash
dp skills read deepmd-install
```

Ask the agent to verify the requested operation in the target environment.
For a simulator, this includes loading the model and evaluating a frame
with the intended pair style, type mapping and device. See
[Agent Skills](../agent-skills.md) for the full catalog and registration
instructions.
