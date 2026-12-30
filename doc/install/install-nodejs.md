# Build the Node.js interface

The Node.js module loads the DeePMD-kit C library. Start with a
[native SDK](install-from-source.md#install-deepmd-kits-c-interface) or
[installed C library](install-from-c-library.md). Set `deepmd_root` to
that prefix and ensure the [model runtime](../inference/cxx.md#model-runtime)
is available on the execution host.

Use Node.js and its matching headers, npm, Python for `node-gyp`, a C++
compiler and a SWIG release supporting your Node.js version. For
example, Node.js 26 can use SWIG 4.5.1 and C++20. Set
`NODEJS_INCLUDE_DIRS` to the directory containing `node.h`. Run the build
from the DeePMD-kit repository root.

```bash
cmake -S . -B build/node \
    -DDEEPMD_C_ROOT="$deepmd_root" \
    -DBUILD_NODEJS_IF=ON \
    -DNODEJS_INCLUDE_DIRS="$NODEJS_INCLUDE_DIRS" \
    -DCMAKE_CXX_STANDARD=20
cmake --build build/node --target deepmd_nodejs
export NODE_PACKAGE="$PWD/build/node/integrations/nodejs/package"
```

The build produces a local npm package. In the application directory
containing your `package.json`, install the module and check that Node.js
can load it.

```bash
npm install --prefix . --install-links "$NODE_PACKAGE"
node -e 'const {DeepPot} = require("deepmd-kit"); console.log(typeof DeepPot)'
```

Expect `function`. Run the [Node.js example](../inference/nodejs.md) with
the water `model.pt2` to check energy, force and virial evaluation.
