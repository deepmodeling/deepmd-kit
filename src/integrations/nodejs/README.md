# DeePMD-kit for Node.js

Evaluate a frozen Deep Potential model using the DeePMD-kit C library.
Use a `.pt2` model compiled for the device that runs Node.js.

## Install

Use [Node.js](https://nodejs.org/) with matching headers, npm, Python and a C++ compiler for [node-gyp](https://github.com/nodejs/node-gyp). Run npm commands in the application directory containing your `package.json`.

For a Linux release with a matching C library archive, install the package in your application directory. Download the matching LibTorch runtime once and source its environment in each shell that runs the application.

```sh
npm install --prefix . deepmd-kit
sdk="$(npm root)/deepmd-kit/libdeepmd_c"
"$sdk/download_libtorch.sh"
. "$sdk/libtorch_env.sh"
```

To use your own DeePMD-kit SDK, [build the local package](https://docs.deepmodeling.com/projects/deepmd/en/latest/install/install-nodejs.html) with SWIG and CMake. Set `NODE_PACKAGE` to the absolute path of the generated `integrations/nodejs/package` directory under your build directory. Install it from your application directory.

```sh
npm install --prefix . --install-links "$NODE_PACKAGE"
```

## Load a model

Place `model.pt2` in the application directory and run the following command to print the cutoff radius in angstroms.

```sh
node -e 'const {DeepPot} = require("deepmd-kit"); console.log(new DeepPot("model.pt2").cutoff())'
```

The [water example](https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/nodejs.html) evaluates the energy, forces and virial for a periodic system.
