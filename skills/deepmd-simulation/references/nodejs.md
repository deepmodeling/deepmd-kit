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
mkdir node-water
cp model.pt2 node-water/
cd node-water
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

- For a Linux release with a matching published C library archive, use
  the npm package of the same version. Its installation retrieves the
  archive. With network access, download the matching LibTorch once,
  then source its environment in each shell used to launch the app.

  ```sh
  npm install --prefix . deepmd-kit@4
  sdk="$(npm root)/deepmd-kit/libdeepmd_c"
  "$sdk/download_libtorch.sh"
  . "$sdk/libtorch_env.sh"
  ```

Check the resolved package and exported constructor. Expect an application
path ending in `deepmd-kit/index.js` and the word `function`.

```sh
node -p 'require.resolve("deepmd-kit")'
node -p 'typeof require("deepmd-kit").DeepPot'
```

## Check a molecule

Save the following as `predict.cjs` beside `model.pt2`. This is the
same H–O–H molecule as the C and C++ example. The model orders types
O, H, so the input indices are 1, 0, 1. The periodic cube has side 10 Å.

```js
const dp = require("deepmd-kit");

function vector(Vector, values) {
    const result = new Vector(values.length);
    values.forEach((value, i) => result.set(i, value));
    return result;
}

const model = new dp.DeepPot("model.pt2");
const coord = vector(dp.vectord, [5.9572, 5, 5, 5, 5, 5, 4.76, 5.927, 5]);
const cell = vector(dp.vectord, [10, 0, 0, 0, 10, 0, 0, 0, 10]);
const types = vector(dp.vectori, [1, 0, 1]);
const forces = new dp.vectord();
const virial = new dp.vectord();
const [energy] = model.compute(0, forces, virial, coord, types, cell);

console.log("Energy (eV)", energy);
console.log("Forces (eV/Å)", Array.from({
    length: forces.size()
}, (_, i) => forces.get(i)));
console.log("Virial (eV)", Array.from({
    length: virial.size()
}, (_, i) => virial.get(i)));
```

```sh
node predict.cjs
```

The call returns the total energy as the first result and fills both
vectors in place. Expect about −465.664 eV, nine force components in atom
order with `x y z` per atom, and nine virial components in row-major order.
Compare against the identically ordered Python example in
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
