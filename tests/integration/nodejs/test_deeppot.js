// SPDX-License-Identifier: LGPL-3.0-or-later
const assert = require('assert').strict;
const deepmd = require(process.argv[3] || 'deepmd-kit');
const model = process.argv[2];

// Constructor overload resolution must preserve the model loader's diagnostic.
assert.throws(
    () => new deepmd.DeepPot(`${model}.missing.pt2`), /\.missing\.pt2/);
const potential = new deepmd.DeepPot(model);

function vector(Type, values) {
  const result = new Type(values.length);
  values.forEach((value, index) => result.set(index, value));
  return result;
}

const types = vector(deepmd.vectori, [1, 0, 1]);
const forces = new deepmd.vectord();
const virial = new deepmd.vectord();

function evaluate(displacement, strain) {
  const x = 1 + strain;
  const coords =
      vector(deepmd.vectord, [x + displacement, 0, 0, 0, 0, 1.5, x, 0, 3]);
  const cell = vector(deepmd.vectord, [10 * x, 0, 0, 0, 10, 0, 0, 0, 10]);
  const [energy] = potential.compute(0, forces, virial, coords, types, cell);
  return energy;
}

// Distinguish the first hydrogen's force from the full cell response.
assert.ok(Number.isFinite(evaluate(0, 0)));
assert.equal(forces.size(), 9);
assert.equal(virial.size(), 9);
const forceX = forces.get(0);
const virialXX = virial.get(0);
const step = 1e-4;
const dEdx = (evaluate(step, 0) - evaluate(-step, 0)) / (2 * step);
const dEds = (evaluate(0, step) - evaluate(0, -step)) / (2 * step);
assert.ok(Math.abs(forceX) > 1e-5);
assert.ok(Math.abs(virialXX) > 1e-5);
assert.ok(Math.abs(forceX + dEdx) < 1e-7);
assert.ok(Math.abs(virialXX + dEds) < 1e-7);
