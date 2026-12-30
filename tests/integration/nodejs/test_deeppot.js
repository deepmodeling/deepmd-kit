// SPDX-License-Identifier: LGPL-3.0-or-later
const assert = require('assert').strict;
const path = require('path');
const deepmd = require(process.argv[3] || 'deepmd-kit');
const model = process.argv[2];

// Internal C++ detail helpers must not leak into the JavaScript module exports.
for (const hidden of ['ParameterLayout', 'check_status', 'frame_count']) {
  assert.equal(deepmd[hidden], undefined);
}

// Constructor overload resolution must preserve the model loader's diagnostic.
assert.throws(
    () => new deepmd.DeepPot(`${model}.missing.pt2`), /\.missing\.pt2/);
const potential = new deepmd.DeepPot(model);
assert.equal(potential.get_type_map(), 'O H');
assert.ok(potential.get_citation_keys().size() >= 1);

function vector(Type, values) {
  const result = new Type(values.length);
  values.forEach((value, index) => result.set(index, value));
  return result;
}

function components(values) {
  return Array.from({length: values.size()}, (_, i) => values.get(i));
}

function compare(actual, expected) {
  assert.equal(actual.size(), expected.length);
  expected.forEach((value, i) => {
    const observed = actual.get(i);
    assert.ok(
        Math.abs(observed - value) < 1e-12,
        `Expected component ${i} to be ${value}, got ${observed}`);
  });
}

const types = vector(deepmd.vectori, [1, 0, 1]);

function evaluate(displacement, strain) {
  const x = 1 + strain;
  const coords = [x + displacement, 0, 0, 0, 0, 1.5, x, 0, 3];
  const cell = [10 * x, 0, 0, 0, 10, 0, 0, 0, 10];
  const forces = new deepmd.vectord();
  const virial = new deepmd.vectord();
  const [energy] = potential.compute(
      0, forces, virial, vector(deepmd.vectord, coords), types,
      vector(deepmd.vectord, cell));
  assert.equal(forces.size(), 9);
  assert.equal(virial.size(), 9);
  return {
    coords,
    cell,
    energy,
    forces: components(forces),
    virial: components(virial),
  };
}

// Distinguish the first hydrogen's force from the full cell response.
const base = evaluate(0, 0);
const forceX = base.forces[0];
const virialXX = base.virial[0];
const step = 1e-4;
const shifted = evaluate(step, 0);
const dEdx = (shifted.energy - evaluate(-step, 0).energy) / (2 * step);
const dEds =
    (evaluate(0, step).energy - evaluate(0, -step).energy) / (2 * step);
assert.ok(Math.abs(forceX) > 1e-5);
assert.ok(Math.abs(virialXX) > 1e-5);
assert.ok(Math.abs(forceX + dEdx) < 1e-7);
assert.ok(Math.abs(virialXX + dEds) < 1e-7);

// Every output must retain frame order across the batched overload.
const singleCoords = vector(deepmd.vectord, base.coords);
const singleCell = vector(deepmd.vectord, base.cell);
const batchEnergies = new deepmd.vectord();
const forces = new deepmd.vectord();
const virial = new deepmd.vectord();
potential.compute(
    batchEnergies, forces, virial,
    vector(deepmd.vectord, [...base.coords, ...shifted.coords]), types,
    vector(deepmd.vectord, [...base.cell, ...shifted.cell]));
compare(batchEnergies, [base.energy, shifted.energy]);
compare(forces, [...base.forces, ...shifted.forces]);
compare(virial, [...base.virial, ...shifted.virial]);

const ensemble =
    new deepmd.DeepPotModelDevi(vector(deepmd.vectorstr, [model, model]));
const mdEnergies = new deepmd.vectord();
const mdForces = new deepmd.vectorvectord();
const mdVirials = new deepmd.vectorvectord();
ensemble.compute(
    mdEnergies, mdForces, mdVirials, singleCoords, types, singleCell);
compare(mdEnergies, [base.energy, base.energy]);
for (let i = 0; i < 2; ++i) {
  compare(mdForces.get(i), base.forces);
  compare(mdVirials.get(i), base.virial);
}

// Two distinct force vectors have a deviation of half their separation.
mdForces.set(1, vector(deepmd.vectord, shifted.forces));
const avgForces = new deepmd.vectord();
const stdForces = new deepmd.vectord();
ensemble.compute_avg(avgForces, mdForces);
ensemble.compute_std_f(stdForces, avgForces, mdForces);
compare(avgForces, base.forces.map((f, i) => (f + shifted.forces[i]) / 2));
const delta = base.forces.map((f, i) => f - shifted.forces[i]);
assert.ok(Math.hypot(...delta) > 1e-8);
compare(
    stdForces, [0, 3, 6].map((i) => Math.hypot(...delta.slice(i, i + 3)) / 2));

// The tensor binding must preserve diagnostics from the selected overload.
const emptyTensor = new deepmd.DeepTensor();
assert.throws(() => new deepmd.DeepTensor(model), /dipole or polar/);
assert.throws(
    () => emptyTensor.compute(
        new deepmd.vectord(), singleCoords, types, singleCell, -1,
        new deepmd.InputNlist()),
    /Expected|nghost/);

const modelDir = path.dirname(model);
{
  const tensor =
      new deepmd.DeepTensor(path.join(modelDir, 'deeptensor_dipole.pt2'));
  assert.equal(tensor.output_dim(), 3);
  assert.equal(tensor.get_type_map(), 'O H');
  const global = new deepmd.vectord();
  const atomic = new deepmd.vectord();
  const translated = base.coords.map((v) => v + 1.7);
  tensor.compute(global, atomic, singleCoords, types, singleCell);
  assert.equal(global.size(), 3);
  assert.equal(atomic.size(), 9);
  const globalShifted = new deepmd.vectord();
  const atomicShifted = new deepmd.vectord();
  tensor.compute(
      globalShifted, atomicShifted, vector(deepmd.vectord, translated), types,
      singleCell);
  let norm = 0;
  for (let c = 0; c < 3; ++c) {
    const sum = atomic.get(c) + atomic.get(3 + c) + atomic.get(6 + c);
    assert.ok(Math.abs(sum - global.get(c)) < 1e-10);
    assert.ok(Math.abs(globalShifted.get(c) - global.get(c)) < 1e-10);
    norm += Math.abs(global.get(c));
  }
  assert.ok(norm > 1e-5);
}

{
  const spinPath = path.join(modelDir, 'deeppot_dpa_spin.pt2');
  const spinModel = new deepmd.DeepSpin(spinPath);
  assert.equal(spinModel.get_use_spin().get(0), true);
  const sc = vector(deepmd.vectord, [0, 0, 0, 2.0, 0, 0]);
  const st = vector(deepmd.vectori, [0, 1]);
  const sb = vector(deepmd.vectord, [10, 0, 0, 0, 10, 0, 0, 0, 10]);
  const sf = new deepmd.vectord();
  const sfm = new deepmd.vectord();
  const sv = new deepmd.vectord();
  const sp = vector(deepmd.vectord, [0, 0, 1.2, 0, 0, 0]);
  const evalSpin = (dz) => {
    sp.set(2, 1.2 + dz);
    const [e] = spinModel.compute(0, sf, sfm, sv, sc, sp, st, sb);
    return e;
  };
  const spinEnergy = evalSpin(0);
  const spinEnsemble =
      new deepmd.DeepSpinModelDevi(vector(deepmd.vectorstr, [spinPath]));
  const magnetic = new deepmd.vectorvectord();
  spinEnsemble.compute(
      mdEnergies, mdForces, magnetic, mdVirials, sc, sp, st, sb);
  compare(mdEnergies, [spinEnergy]);
  compare(magnetic.get(0), components(sfm));
  const fmZ = sfm.get(2);
  const dEdSz = (evalSpin(step) - evalSpin(-step)) / (2 * step);
  assert.ok(Math.abs(fmZ) > 1e-5);
  assert.ok(Math.abs(fmZ + dEdSz) < 1e-7);
}
