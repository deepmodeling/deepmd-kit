# Supply forces to i-PI

[i-PI](https://ipi-code.org/) integrates the nuclei. The
[`dp_ipi` client](../install/install-ipi.md) supplies energy, forces and
virial at the positions and cell requested by the server.
The client passes a periodic cell on every force request. Use a model
for periodic systems with fixed atom types. Check that any stored model
defaults describe every frame.

## Run two steps with water

Run both commands on the same host from the extracted `water/` directory
of the {ref}`water example <water-example>` or a copy of `examples/` from
a source checkout. Keep the [frozen CPU model](../freeze/freeze.md)
`model.pt2` beside `deployment/`. The example includes these three files.

- {download}`input.xml <../../examples/deployment/ipi/input.xml>` defines a one-bead NVE run with a 0.5 fs time step.
- {download}`conf.xyz <../../examples/deployment/ipi/conf.xyz>` contains the starting cell, atom names and positions in Å.
- {download}`water.json <../../examples/deployment/ipi/water.json>` connects the client to this simulation.

Start the server from the working directory containing `model.pt2`.

```{include} ../../examples/deployment/ipi/README.md
---
start-after: <!-- ipi-server -->
end-before: <!-- /ipi-server -->
---
```

Wait for the server to report that it created the `deepmd-water` socket.
In a second terminal with the same working directory and environment, run

```{include} ../../examples/deployment/ipi/README.md
---
start-after: <!-- ipi-driver -->
end-before: <!-- /ipi-driver -->
---
```

Both processes should exit after two steps. Check `simulation.out` for
steps 0, 1 and 2, potential energy in eV and temperature in K. Compare
the first energy with the [Python prediction](../inference/python.md#predict-one-periodic-frame)
for the same 192-atom cell. Small differences can arise from the
conversion between eV and Hartree. Use a validated potential
for physical sampling.

## Match the client to your simulation

```{literalinclude} ../../examples/deployment/ipi/water.json
---
language: json
---
```

`graph_file` names the model compiled for the client device. `coord_file`
supplies the atom count and names in server order. Put only the positive
integer atom count on the first line of the XYZ file and a comment on
the second line. Each atom record
contains the name followed by 3, 6 or 9 fields. The client maps each
name through `atom_type`, whose values are zero-based indices into the
model's type map. For `["O", "H"]`, oxygen maps to 0 and hydrogen to 1.
The server sends coordinates on every force request. A difference in atom
order can silently assign a force to the wrong element.

Keep the `verbose` key. Set it to `true` to trace requests. With
`use_unix` set to `true`, set `host` to the XML `<address>` and use a
distinct name for each concurrent simulation. The client connects to
`/tmp/ipi_deepmd-water` for `host` equal to `deepmd-water`. Supply an
integer `port` even though Unix sockets ignore its value. For TCP, use
`mode="inet"` in `<ffsocket>`, set `use_unix` to `false` and supply the
reachable server hostname and matching port as an integer from 1 to 65535.

The socket protocol uses bohr, Hartree and Hartree/bohr for lengths,
energies and forces. Virials are in Hartree. The client handles conversion
to and from Å, eV and eV/Å. Set output units in the XML.

For path-integral sampling, choose the bead count and ensemble in i-PI.
Start several clients on the same socket to evaluate beads concurrently.
Use identical models and atom ordering across clients.
