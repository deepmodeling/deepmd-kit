# Install with an AI agent

Identify the machine and device that will run the calculation, the
directory the agent may write to and the interface you need. Before
installation, point the agent at `skills/deepmd-install/SKILL.md` in
your checkout or source distribution. The [wheel](/skills/deepmd-install/references/packages.md) carries
the same guide at `deepmd/_skills/deepmd-install/SKILL.md`. Keep the
`references/` directory with it.

For example, to check a supplied package, give the agent this task.

> Read the installation guide in the wheel. In the empty work directory
> I provided, create a Python 3.13 environment and install the wheel with
> its matching dependencies. Leave existing environments unchanged.
> Stop on a version mismatch or a failed command. Run the CPU water
> example, report both checkpoint paths and the number of frames tested,
> and compare the detail files with the Python predictions.

For an existing installation, read the bundled guide offline.

```sh
dp skills read deepmd-install
```

For a simulator, specify the host, model, atom mapping, device and
observables to verify on a single structure. See [Agent Skills](../agent-skills.md)
for the catalog.
