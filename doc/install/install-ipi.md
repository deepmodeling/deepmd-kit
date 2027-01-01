# Install the i-PI client and server

The [i-PI server](https://ipi-code.org/) advances the nuclei. The
DeePMD-kit client `dp_ipi` returns energies, forces and virials over a
socket. Install the server in its Python environment.

```bash
python -m pip install 'ipi>=3.3.0'
command -v i-pi
```

## Build the client

Follow the [client build instructions](/skills/deepmd-install/references/native.md)
for `dp_ipi`. Keep the matching SDK and LibTorch libraries available at runtime.

To verify communication, follow [Run i-PI](../third-party/ipi.md).
Start the server first and use the same socket address in both inputs.
