# Run two water dynamics steps with i-PI

Use the CPU `model.pt2` from the [DPA4C quickstart](../../quickstart/README.md).
Install i-PI and the `dp_ipi` driver. Run both commands on the same host
from the directory containing `model.pt2` and `deployment/`, either the
extracted `water/` or a copy of `examples/`. The example includes the
[server input](input.xml), [initial structure](conf.xyz) and
[driver configuration](water.json).

Start the server in the first terminal.

<!-- ipi-server -->

```bash
i-pi deployment/ipi/input.xml
```

<!-- /ipi-server -->

The XML address and JSON `host` are both `deepmd-water`. The driver
requires an integer `port` but ignores its value for Unix sockets.
When i-PI creates `/tmp/ipi_deepmd-water`, start the driver in a second
terminal with the same working directory and environment.

<!-- ipi-driver -->

```bash
dp_ipi deployment/ipi/water.json
```

<!-- /ipi-driver -->

[The XYZ file](conf.xyz) gives the first frame of the tiny water dataset
in Å. The driver reads the atom order and maps O to 0 and H to 1.
i-PI initializes the velocities at 300 K and takes two 0.5 fs steps at
constant volume and energy.

<!-- ipi-result -->

Check `simulation.out` for steps 0, 1 and 2, with potential energy in eV
and temperature in K. The initial potential energy should be near
−29888.07 eV. Small differences from the Python value are expected from
the conversion between eV and atomic units.

<!-- /ipi-result -->
