// SPDX-License-Identifier: LGPL-3.0-or-later
const deepmd = require('deepmd-kit');

function vector(Vector, values) {
  const result = new Vector(values.length);
  values.forEach((value, i) => result.set(i, value));
  return result;
}

function components(values) {
  return Array.from({length: values.size()}, (_, i) => values.get(i));
}

const model = new deepmd.DeepPot('model.pt2');
const coord = vector(deepmd.vectord, [5.9572, 5, 5, 5, 5, 5, 4.76, 5.927, 5]);
const cell = vector(deepmd.vectord, [10, 0, 0, 0, 10, 0, 0, 0, 10]);
const atype = vector(deepmd.vectori, [1, 0, 1]);
const force = new deepmd.vectord();
const virial = new deepmd.vectord();
const [energy] = model.compute(0, force, virial, coord, atype, cell);

console.log('Energy (eV)', energy);
console.log('Forces (eV/Å)', components(force));
console.log('Virial (eV)', components(virial));
