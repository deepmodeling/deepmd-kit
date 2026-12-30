# Predict with Node.js

Start in a fresh application directory containing a `package.json` file. [Install the Node.js interface](../install/install-nodejs.md) there and make the [native runtime](cxx.md#model-runtime) available. Copy the `model.pt2` package from the {ref}`water example <water-example>` to that directory. Run on the same device type used for freezing.

Save the following program as `predict.cjs` beside `model.pt2`. It evaluates the same single water molecule as the [C and C++ examples](cxx.md). The model orders types as O, H. The coordinates are ordered H, O, H, so their type indices are `[1, 0, 1]`. The cubic cell has a side length of 10 Å.

```js
const deepmd = require("deepmd-kit");

function vector(Vector, values) {
    const result = new Vector(values.length);
    values.forEach((value, i) => result.set(i, value));
    return result;
}

const model = new deepmd.DeepPot("model.pt2");
const coord = vector(deepmd.vectord, [5.9572, 5, 5, 5, 5, 5, 4.76, 5.927, 5]);
const cell = vector(deepmd.vectord, [10, 0, 0, 0, 10, 0, 0, 0, 10]);
const atype = vector(deepmd.vectori, [1, 0, 1]);
const force = new deepmd.vectord();
const virial = new deepmd.vectord();
const [energy] = model.compute(0, force, virial, coord, atype, cell);

console.log("Energy (eV)", energy);
console.log("Forces (eV/Å)", Array.from({
    length: force.size()
}, (_, i) => force.get(i)));
console.log("Virial (eV)", Array.from({
    length: virial.size()
}, (_, i) => virial.get(i)));
```

Run the program from that directory.

```sh
node predict.cjs
```

The first returned value is the total energy, approximately −465.664 eV in the DPA4C Nano CPU example. The call fills the two output vectors in place. For this molecule, the force vector has nine components in atom order with $x,y,z$ for each atom. The virial has nine components in row-major order, `xx xy xz yx yy yz zx zy zz`.
