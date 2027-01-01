# Install the Node.js interface

The Node.js interface uses the header-only C++ wrapper of the DeePMD-kit C API.

## Install from npm

```sh
npm install deepmd-kit
```

## Build from source

Install [Node.js](https://nodejs.org/), [SWIG](https://www.swig.org) with support for your Node.js version, and [node-gyp](https://github.com/nodejs/node-gyp). Set `NODEJS_INCLUDE_DIRS` to the directory containing `node.h`. Set `CMAKE_CXX_STANDARD` if the Node.js headers require a newer C++ standard than the configured build.

From the repository root, add the Node.js interface to a [configured C++ build](./install-from-source.md). This example uses `build` as the build directory and `deepmd_root` as the SDK installation prefix.

```sh
cmake -S source -B build -DBUILD_NODEJS_IF=ON \
    -DNODEJS_INCLUDE_DIRS=/path/to/node/include/node
cmake --build build
cmake --install build --component sdk --prefix "$deepmd_root"
```

To use an existing C API installation, pass `-DDEEPMD_C_ROOT=/path/to/prefix` when configuring the build. The Node.js package uses that installation's headers and library.

The generated npm package is in `build/nodejs/package`. To work in `source/nodejs` instead, copy `binding.gyp` and `deepmdJAVASCRIPT_wrap.cxx` from the generated package into that directory. Run the following commands in the chosen package directory.

```sh
npm install
npm link
```

In your application directory, run `npm link deepmd-kit` and load the package.

```js
const deepmd = require("deepmd-kit");
```
