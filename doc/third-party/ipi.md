# Supply forces to i-PI

[i-PI](https://ipi-code.org/) integrates the nuclei. The
[`dp_ipi` client](../install/install-ipi.md) supplies energy, forces and
virial at the positions and cell requested by the server.

Follow the [i-PI guide](/skills/deepmd-simulation/references/ipi.md) to
start the server and client. Choose a periodic CPU entry that accepts positions and cell in `float64`
and atom types in `int64`. The entry must return energy, forces and virial
in `float64`. The model weights can use a different precision. For any
additional condition, the program must declare a default or fixed value
appropriate for every frame.

## Run two steps with water

Run both commands on the same host from the extracted `water/` directory
of the {doc}`water example </examples/quickstart/README>` or a copy of `examples/` from
a source checkout. Keep the [frozen CPU model](../freeze/freeze.md)
`model.pt2` beside `deployment/`. The example includes these three files.

- {download}`input.xml <../../examples/deployment/ipi/input.xml>` defines a one-bead NVE run with a 0.5 fs time step.
- {download}`conf.xyz <../../examples/deployment/ipi/conf.xyz>` contains the starting cell, atom names and positions in Å.
- {download}`water.json <../../examples/deployment/ipi/water.json>` connects the client to this simulation.

Run the [two-terminal example](/examples/deployment/ipi/README.md).
Compare the first potential energy with the [Python prediction](/skills/deepmd-predict/references/model-artifacts.md#predict-one-periodic-frame)
for the same 192-atom cell. Use a validated potential for physical sampling.

## Match the client to your simulation

```{literalinclude} ../../examples/deployment/ipi/water.json
---
language: json
---
```

`graph_file` names the model compiled for the client device. `coord_file`
supplies the real atom count and names in server order. Check the
selected entry’s slot capacity separately. Keep padding out of the XYZ
file. Put only the positive
integer atom count on the first line of the XYZ file and a comment on
the second line. Each atom record contains the name followed by 3, 6 or 9
fields. The client maps each name through `atom_type`, whose values are
zero-based indices into the model's type map. For `["O", "H"]`, oxygen maps to 0 and hydrogen to 1.
The server sends coordinates on every force request. A difference in atom
order can silently assign a force to the wrong element.

Set `verbose` to `true` to trace requests and energies. It defaults to
`false`. For Unix sockets, set `use_unix` to `true` and `host` to the XML
`<address>`. Choose a distinct name for each concurrent simulation. The
client connects to `/tmp/ipi_deepmd-water` for `host` equal to `deepmd-water`.
Unix sockets ignore `port` and allow it to be omitted. For TCP, use
`mode="inet"` in `<ffsocket>`, set `use_unix` to `false` and supply the
reachable server hostname and matching port as an integer from 1 to 65535.

The socket protocol uses bohr, Hartree and Hartree/bohr for lengths,
energies and forces. The client converts to and from Å, eV and eV/Å
and returns all nine virial components in Hartree. Set output units in
the XML.

For path-integral sampling, choose the bead count and ensemble in i-PI.
Start several clients on the same socket to evaluate beads concurrently.
Use identical models and atom ordering across clients.
