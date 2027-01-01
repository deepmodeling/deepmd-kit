# Install the Node.js interface

Use Node.js with matching headers, npm, Python and a C++ compiler for
`node-gyp`. Run npm commands in the application directory containing
`package.json`.

## Use a released module

For CPU inference on Linux x86-64, choose a release with a matching
`libdeepmd_c.tar.gz` archive. On other platforms, [build against a local SDK](#build-against-a-local-sdk).
The installer uses `curl` and `tar` to obtain the C library. Download the
matching LibTorch libraries and load their environment in each shell
that runs the application. Set `DEEPMD_VERSION` to the chosen npm
release number. Leaving it unset selects an available 4.x version.

```bash
npm install --prefix . "deepmd-kit@${DEEPMD_VERSION:-4}" &&
sdk="$(npm root)/deepmd-kit/libdeepmd_c" &&
(cd "$sdk" && ./download_libtorch.sh) &&
. "$sdk/libtorch_env.sh"
```

## Build against a local SDK

Start with a [native SDK](install-from-source.md#install-deepmd-kits-c-interface)
or [installed C library](install-from-c-library.md). Set `deepmd_root` to
that prefix and ensure the [model runtime](../inference/cxx.md#model-runtime)
is available on the execution host.

Put a compatible `swig` executable on `PATH`. For example,
Node.js 26 can use SWIG 4.5.1 and C++20. Set
`NODEJS_INCLUDE_DIRS` to the directory containing `node.h`. Run the build
from the DeePMD-kit repository root.

```bash
cmake -S . -B build/node \
    -DDEEPMD_C_ROOT="$deepmd_root" \
    -DBUILD_NODEJS_IF=ON \
    -DSWIG_EXECUTABLE="$(command -v swig)" \
    -DNODEJS_INCLUDE_DIRS="$NODEJS_INCLUDE_DIRS" \
    -DCMAKE_CXX_STANDARD=20
cmake --build build/node --target deepmd_nodejs
export NODE_PACKAGE="$PWD/build/node/integrations/nodejs/package"
```

Keep `NODE_PACKAGE` set to the absolute path of the generated package.
In the application directory, install the module.

```bash
npm install --prefix . --install-links "$NODE_PACKAGE"
```

For an offline build with npm 11, export
`npm_package_config_node_gyp_nodedir` to the Node.js prefix containing
`include/node/node.h` and add `--offline` to the install command.

## Check the module

In the application directory, check that Node.js can load the module.

```bash
node -e 'const {DeepPot} = require("deepmd-kit"); console.log(typeof DeepPot)'
```

Expect `function`. Run the [Node.js example](../inference/nodejs.md) with
the water `model.pt2` to check energy, force and virial evaluation.
