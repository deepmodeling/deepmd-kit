# Install i-PI

The [i-PI server](https://ipi-code.org/) integrates atomic positions. The
DeePMD-kit client `dp_ipi` evaluates energy, forces and virials. They
communicate over a Unix domain socket or a network socket.

When using a wheel that provides the driver, install the
[Python package with the `ipi` extra](easy-install.md#install-simulation-tools).
For a source build, compile the driver with the package and install the
server in the same environment.

```bash
DP_ENABLE_IPI=1 python -m pip install '.[torch,ipi]'
```

The [standalone SDK](install-from-source.md#install-deepmd-kits-c-interface)
also installs the client. In this case, install the server separately.

```bash
python -m pip install ipi
```

See [running i-PI](../third-party/ipi.md) for the model and socket setup
and the [i-PI repository](https://github.com/i-pi/i-pi) for server details.
