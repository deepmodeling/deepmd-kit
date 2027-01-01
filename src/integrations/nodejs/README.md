# DeePMD-kit for Node.js

Evaluate a frozen Deep Potential model using the DeePMD-kit C library.
Use a `.pt2` model compiled for the device that runs Node.js.

## Install

On Linux or macOS, use [Node.js](https://nodejs.org/) with matching headers, npm, Python and a C++ compiler for [node-gyp](https://github.com/nodejs/node-gyp). Run npm commands in the application directory containing your `package.json`.

### Linux x86-64 CPU release

Choose a DeePMD-kit release with a matching `libdeepmd_c.tar.gz` archive. Set `DEEPMD_VERSION` to the chosen npm release number. Leaving it unset selects an available 4.x version. Installation uses `curl` and `tar`. Download LibTorch once and source its environment in each shell that runs the application.

```sh
npm install --prefix . "deepmd-kit@${DEEPMD_VERSION:-4}" &&
sdk="$(npm root)/deepmd-kit/libdeepmd_c" &&
(cd "$sdk" && ./download_libtorch.sh) &&
. "$sdk/libtorch_env.sh"
```

### Local SDK

[Build the local package](https://docs.deepmodeling.com/projects/deepmd/en/latest/install/install-nodejs.html) with SWIG and CMake. Set `NODE_PACKAGE` to the absolute path of `integrations/nodejs/package` under your build directory. Keep the linked SDK in place. In each application shell, make its model runtime and LibTorch libraries available to the dynamic linker.

```sh
npm install --prefix . --install-links "$NODE_PACKAGE"
```

For an offline build with npm 11, export `npm_package_config_node_gyp_nodedir` pointing to the Node.js prefix containing `include/node/node.h` and add `--offline` to the install command.

## Load a model

Place `model.pt2` in the application directory and run the following command to print the cutoff radius in angstroms.

```sh
node -e 'const {DeepPot} = require("deepmd-kit"); console.log(new DeepPot("model.pt2").cutoff())'
```

The [water example](https://docs.deepmodeling.com/projects/deepmd/en/latest/inference/nodejs.html) evaluates the energy, forces and virial for a periodic system.
