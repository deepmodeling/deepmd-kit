# Run two water dynamics steps with i-PI

Use the CPU `model.pt2` from the [DPA4C quickstart](../../quickstart/README.md).
Install i-PI and the `dp_ipi` driver. Run both commands from `examples/`.

Start the server in the first terminal.

```sh
i-pi deployment/ipi/input.xml
```

When i-PI creates the `deepmd-water` Unix socket, start the driver in
a second terminal on the same host.

```sh
dp_ipi deployment/ipi/water.json
```

[The XYZ file](conf.xyz) gives the first frame of the tiny water dataset
in Å. The driver reads the atom order and maps O to 0 and H to 1.
i-PI initializes the velocities at 300 K and takes two 0.5 fs steps at
constant volume and energy.

Check `simulation.out` for steps 0, 1 and 2, with potential energy in eV
and temperature in K. The initial potential energy should be near
−29888.07 eV. Small differences from the Python value are expected from
the conversion between eV and atomic units.
