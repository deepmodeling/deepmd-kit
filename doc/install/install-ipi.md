# Install the i-PI client and server

The [i-PI server](https://ipi-code.org/) advances the nuclei. The
DeePMD-kit client `dp_ipi` returns energies, forces and virials over a
socket. Install the server in its Python environment.

```bash
python -m pip install 'ipi>=3.3.0'
command -v i-pi
```

## Build the client

Start with the [native SDK](install-from-source.md#install-deepmd-kits-c-interface)
and its matching LibTorch installation. Set `SDK` to the absolute SDK
installation prefix containing `lib/cmake/DeePMD`. Run the following
commands from the DeePMD-kit source root on Linux or macOS. Use a fresh
prefix for the client.

```bash
export CLIENT="$PWD/ipi-client"
cmake -S src/integrations/ipi -B build/ipi \
    -DCMAKE_PREFIX_PATH="$SDK" -DCMAKE_INSTALL_PREFIX="$CLIENT" &&
cmake --build build/ipi &&
cmake --install build/ipi
export PATH="$CLIENT/bin:$PATH"
dp_ipi
```

Expect a usage message requesting an input file. The client links to
`DeePMD::c` and installs its executable and licenses separately from the
SDK. Keep the matching SDK and LibTorch libraries available at runtime.

To verify communication, follow [Run i-PI](../third-party/ipi.md).
Start the server first and use the same socket address in both inputs.
