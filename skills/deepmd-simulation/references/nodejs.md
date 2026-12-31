# Evaluate a potential in Node.js

Use Node.js, its matching development headers, npm, Python for `node-gyp`
and a C++ compiler. The module links to the DeePMD-kit C library. The
model runtime must match the library and the `.pt2` export must match
the execution device. See `dp skills read deepmd-install references/native.md`
and `dp skills read deepmd-freeze`.

## Install in a separate application directory

Start in `water/` with the CPU export from `dp skills read deepmd-simulation`.
Use a fresh directory so npm installs only in this application.

```sh
mkdir node-water &&
cp model.pt2 deployment/native/predict.cjs node-water/ &&
cd node-water &&
printf '{"private":true}\n' > package.json
```

Choose one package source.

- For a supplied local npm package, set `NODE_PACKAGE` to its absolute
  directory. Keep its linked SDK in place. With local matching Node.js
  headers this route can run offline. For npm with a local Node.js
  installation, set `npm_package_config_node_gyp_nodedir` to the prefix
  containing `include/node/node.h` to use those headers.

  ```sh
  npm install --prefix . --install-links "$NODE_PACKAGE"
  ```

- For CPU inference on Linux x86-64, set `DEEPMD_VERSION` to the npm
  release number with the matching C library archive. Leaving it unset
  selects an available 4.x release. The installer retrieves the archive.
  With network access, download the matching LibTorch once,
  then source its environment in each shell used to launch the app.

  ```sh
  npm install --prefix . "deepmd-kit@${DEEPMD_VERSION:-4}" &&
  sdk="$(npm root)/deepmd-kit/libdeepmd_c" &&
  (cd "$sdk" && ./download_libtorch.sh) &&
  . "$sdk/libtorch_env.sh"
  ```

Check the resolved package and exported constructor. Expect an application
path ending in `deepmd-kit/index.js` and the word `function`.

```sh
node -p 'require.resolve("deepmd-kit")'
node -p 'typeof require("deepmd-kit").DeepPot'
```

## Check a molecule

The bundled `predict.cjs` evaluates the same H–O–H molecule as the C and
C++ programs. The model orders types O, H, so the input indices are
1, 0, 1. The periodic cube has side 10 Å.

```sh
node predict.cjs
```

The call returns the total energy as the first result and fills both
vectors in place. Expect about −465.664 eV, nine force components in atom
order with `x y z` per atom, and nine virial components in row-major order.
Compare with the C++ and Python results for the same molecule in
`dp skills read deepmd-simulation references/sdk.md`.

## Build a local package if needed

Use a matching unpacked DeePMD-kit source distribution, the installed SDK
prefix `deepmd_root`, CMake and a SWIG release with JavaScript support for
your Node.js version. For example, Node.js 26 works with SWIG 4.5.1 and
C++20. Set `NODEJS_INCLUDE_DIRS` to the directory containing `node.h`.
From the root of the source distribution, check the SWIG version and
pass that executable to CMake.

```sh
swig -version
cmake -S . -B build/node -DDEEPMD_C_ROOT="$deepmd_root" \
    -DBUILD_NODEJS_IF=ON -DNODEJS_INCLUDE_DIRS="$NODEJS_INCLUDE_DIRS" \
    -DSWIG_EXECUTABLE="$(command -v swig)" -DCMAKE_CXX_STANDARD=20
cmake --build build/node --target deepmd_nodejs
export NODE_PACKAGE="$PWD/build/node/integrations/nodejs/package"
```

Return to the application directory to install this local package.
If the constructor loads but opening a model fails, verify the runtime
and operator libraries in the current shell. On Linux, use
`ldd node_modules/deepmd-kit/build/Release/deepmd-kit.node` to identify
the linked C library.
