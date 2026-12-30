# Predict with Node.js

Run this example in the application directory where you [installed the Node.js module](../install/install-nodejs.md). Make the [native runtime](cxx.md#model-runtime) available on the device type used for freezing. Copy `model.pt2` and `deployment/native/predict.cjs` from the {ref}`water example <water-example>` into the application directory.

The script evaluates the same single water molecule as the [C and C++ examples](cxx.md). The model orders types as O, H. The coordinates are ordered H, O, H, so their type indices are `[1, 0, 1]`. The cubic cell has a side length of 10 Å.

```{literalinclude} ../../examples/deployment/native/predict.cjs
---
language: js
---
```

Run the program from that directory.

```sh
node predict.cjs
```

Compare the total energy in eV, forces in eV/Å and virial in eV with the [native client results](cxx.md#build-and-run-the-examples). The call fills the two output vectors in place. For this molecule, the force vector has nine components in atom order with $x,y,z$ for each atom. The virial has nine components in row-major order, `xx xy xz yx yy yz zx zy zz`.
