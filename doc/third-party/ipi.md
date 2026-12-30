# Supply forces to i-PI

[i-PI](https://ipi-code.org/) integrates the nuclei. The
[`dp_ipi` client](../install/install-ipi.md) supplies energy, forces and
virial at the positions and cell requested by the server.

## Run two steps with water

Run from `examples/` in a source checkout, or from the `water` directory
of the {doc}`quick start <../getting-started/quick_start>`. Keep the
[frozen CPU model](../freeze/freeze.md) `model.pt2` in the working directory.
If you extracted the quick start, save these three files under `deployment/ipi/`.

- {download}`input.xml <../../examples/deployment/ipi/input.xml>` defines a one-bead NVE run with a 0.5 fs time step.
- {download}`conf.xyz <../../examples/deployment/ipi/conf.xyz>` contains the starting cell, atom names and positions in Å.
- {download}`water.json <../../examples/deployment/ipi/water.json>` connects the client to this simulation.

Start the server from the working directory containing `model.pt2`.

```bash
i-pi deployment/ipi/input.xml
```

Wait for the server to report that it created the `deepmd-water` socket.
In a second terminal with the same working directory and environment, run

```bash
dp_ipi deployment/ipi/water.json
```

Both processes should exit after two steps. Check `simulation.out` for
steps 0, 1 and 2, potential energy in eV and temperature in K. Compare
the first energy with the [Python prediction](../inference/python.md) on
the same cell. Both give about −29888.07 eV on CPU. Small differences can
arise from the conversion between eV and Hartree. Use a validated potential
for physical sampling.

## Match the client to your simulation

```{literalinclude} ../../examples/deployment/ipi/water.json
---
language: json
---
```

`graph_file` names the model compiled for the client device. `coord_file`
supplies the atom count and names in server order. The client reads each
name through `atom_type`, whose values are zero-based indices into the
model's type map. For `["O", "H"]`, oxygen maps to 0 and hydrogen to 1.
The server sends coordinates on every force request. A difference in atom
order can silently assign a force to the wrong element.

With `use_unix` set to `true`, set `host` to the XML `<address>` and use a
distinct name for each concurrent simulation. The client ignores `port` in
this mode. For TCP, use `mode="inet"` in `<ffsocket>`, set `use_unix` to
`false` and supply the reachable server hostname and matching `<port>`.

The socket protocol uses bohr, Hartree and Hartree/bohr for lengths,
energies and forces. Virials are in Hartree. The client handles conversion
to and from Å, eV and eV/Å. Set output units in the XML.

For path-integral sampling, choose the bead count and ensemble in i-PI.
Start several clients on the same socket to evaluate beads concurrently.
Use identical models and atom ordering across clients.
