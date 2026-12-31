# Install the i-PI client and server

The [i-PI server](https://ipi-code.org/) advances the atoms. The
DeePMD-kit client `dp_ipi` returns energies, forces and virials over a
socket. Install the client on Linux or macOS using one of the following methods.

## Python package

For a released wheel that contains the driver, install the `ipi` extra
to obtain the server in the same environment.

```bash
python -m pip install --only-binary=deepmd-kit 'deepmd-kit[ipi]>=4,<5'
dp_ipi
```

Expect a usage message requesting an input file. If the wheel lacks
`dp_ipi`, use the [Python source build](install-from-source.md#install-the-python-interface).
Enable the driver at build time from the repository root.

```bash
DP_ENABLE_IPI=1 python -m pip install '.[ipi]'
dp_ipi
```

## Native SDK

The [standalone SDK](install-from-source.md#install-deepmd-kits-c-interface)
installs the client in its `bin` directory. You can also
[build the client against an existing C library](install-from-c-library.md).
Install the server in a Python environment on the machine that will run it.

```bash
python -m pip install ipi
```

To verify communication, follow [Run i-PI](../third-party/ipi.md).
Start the server first and use the same socket address in both inputs.
