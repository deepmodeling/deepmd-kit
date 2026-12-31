# Supply forces to i-PI

i-PI advances the nuclei. The `dp_ipi` client supplies potential energy,
forces and virial over a socket. Install the server in the environment
that runs it and check the client in the environment that runs the model.

```sh
python -m pip install ipi
command -v i-pi
command -v dp_ipi
dp_ipi
```

Expect a usage message requesting `input.json`. If the wheel lacks the
client, see `dp skills read deepmd-install references/native.md`. With a
native SDK, use `"$deepmd_root/bin/dp_ipi"` in place of `dp_ipi`.

## Start the server, then the client

Use two terminals on the same host, both in the `water/` directory from
`dp skills read deepmd-simulation` with the CPU export `model.pt2`.
The example provides all three input files. Check that the client reads
the same atom sequence as the server.

```sh
cat deployment/ipi/water.json
head -n 5 deployment/ipi/conf.xyz
i-pi deployment/ipi/input.xml
```

Wait until the server creates the Unix socket `/tmp/ipi_deepmd-water`,
then run the client in the second terminal.

```sh
dp_ipi deployment/ipi/water.json
```

The XML selects one bead, velocities initialized at 300 K and two NVE
steps of 0.5 fs. After both programs exit, inspect the server output.

```sh
cat simulation.out
```

Expect rows for steps 0, 1 and 2 with potential energy in eV and
temperature in K. Compare the initial potential energy, about −29888.07 eV,
with Python on the first periodic water frame. A difference of a few
meV in this total can arise from the conversion through atomic units
and rounding in the output.
The socket uses bohr, Hartree and Hartree/bohr for lengths, energies and
forces. Virials use Hartree. The client performs the conversions.

## Adapt the inputs

Start with copies of the supplied XML, XYZ and JSON. Resolve paths from
each process's working directory. Keep all keys in the JSON.

| Key                | Value to supply                                                                                                                                    |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `graph_file`       | A `.pt2` energy model compiled for the client device, usable with coordinates, types and cell alone                                                |
| `coord_file`       | XYZ with a positive integer atom count alone on line 1, a comment on line 2, then one `name x y z` row per atom in server order                    |
| `atom_type`        | Map each XYZ name to its zero-based model index, e.g. `{"O": 0, "H": 1}` for `["O", "H"]`                                                          |
| `use_unix`, `host` | For a local socket use `true` and the XML `<address>`. Choose a distinct name for each concurrent simulation.                                      |
| `port`             | Required integer, ignored for Unix sockets. For TCP use the XML port (1–65535), `mode="inet"`, `use_unix` false and the server hostname as `host`. |
| `verbose`          | Set to `true` to trace requests and the client energy in eV.                                                                                       |

The XYZ reader also accepts six or nine fields after the name. The
client uses the names from this file. The server sends the positions
and cell for each force request. The client always evaluates a periodic
cell. It checks atom counts and type
index ranges, but an incorrect permutation of names can still assign
forces to the wrong elements. If the server waits indefinitely, inspect
the client error, socket name and mode, then check the model and paths.
For a multi-bead run, set the bead count in the XML and launch several
clients with identical weights and atom order on the same socket. Assign
each GPU client its intended visible device before launch.
