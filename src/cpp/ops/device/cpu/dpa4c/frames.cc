// SPDX-License-Identifier: LGPL-3.0-or-later
#include "dpa4c/frames.h"

#include <ATen/ATen.h>
#include <torch/library.h>

#include <map>

#include "device/cpu/fitting/graph_fitting.h"
#include "device/cpu/graph/edge_force_virial.h"
#include "device/cpu/graph/neighbor_search.h"
#include "dpa4c/payload.h"
#include "graph_compress.h"
#include "ops/registration/operators.h"

namespace {

using Tensors = std::vector<at::Tensor>;

// A single-block, nonmagnetic descriptor, shared scalar fitting and physical
// response. The first sixteen tensors follow dpa4c_graph_compress. The two
// vectors after them carry geometry scalars and the fitting layout. Remaining
// tensors are the hidden matrices, biases, scalar head and per-type offsets.
Tensors frames(const Tensors& inputs,
               const Tensors& state,
               const std::vector<std::string>& names) {
  TORCH_CHECK(inputs.size() == 2 || inputs.size() == 3,
              "Expected positions, atom types and optionally a cell");
  const auto& positions = inputs[0];
  const auto& types = inputs[1];
  const bool periodic = inputs.size() == 3;
  TORCH_CHECK(positions.dim() == 3 && positions.size(2) == 3 &&
                  types.sizes() == positions.sizes().slice(0, 2) &&
                  types.scalar_type() == at::kLong &&
                  (!periodic ||
                   inputs[2].sizes() == at::IntArrayRef({types.size(0), 3, 3})),
              "Invalid DPA4C frame layout");
  const auto depth = deepmd_dpa4c::fitting_depth(state);
  TORCH_CHECK(state[16].numel() == 6, "Expected one CPU descriptor block");
  const auto* geometry = state[16].const_data_ptr<double>();
  const auto* layout = state[17].const_data_ptr<int64_t>();
  TORCH_CHECK(state.size() == 21 + 2 * depth, "Invalid fitting layer count");
  const Tensors weights(state.begin() + 18, state.begin() + 18 + depth);
  const Tensors biases(state.begin() + 18 + depth, state.end() - 3);
  const std::vector<int64_t> residuals(layout + 3, layout + 3 + depth);
  const auto& bias = state.back();
  TORCH_CHECK(
      bias.numel() + 1 == state[5].size(0) &&
          types.ge(-1).logical_and(types.lt(bias.numel())).all().item<bool>(),
      "Atom type outside the DPA4C table");
  const auto tally = deepmd_dpa4c::requested_tally(names);
  const bool per_atom = tally == deepmd::Tally::Atomic;
  const bool derivatives = deepmd::needs_forces(tally);
  const auto valid = types.ge(0);
  const auto energy = at::zeros({types.size(0)}, at::kDouble);
  const auto atomic = at::zeros(types.sizes(), at::kDouble);
  const auto force = at::zeros_like(positions);
  const auto virial = at::zeros({types.size(0), 3, 3}, positions.options());
  const auto moments =
      per_atom
          ? at::zeros({types.size(0), types.size(1), 3, 3}, positions.options())
          : at::Tensor{};
  const auto empty = at::empty({0}, at::kFloat);
  const auto cells = periodic ? inputs[2].to(positions.scalar_type()) : empty;
  for (int64_t i = 0; i < types.size(0); ++i) {
    const auto rows = at::nonzero(valid[i]).flatten();
    const auto n = rows.numel();
    if (!n) {
      continue;
    }
    const auto local = types[i].index_select(0, rows);
    auto [index, delta, mask, offsets, order, source_offsets] =
        deepmd::neighbor_graph(positions[i].index_select(0, rows),
                               periodic ? cells[i] : empty, periodic,
                               geometry[2], at::kFloat);
    deepmd_dpa4c::Payload model{
        index,       mask,        empty,       offsets,     local,
        state[0],    {},          {},          state[3],    state[4],
        state[5],    state[6],    state[7],    state[8],    state[9],
        state[10],   state[11],   state[12],   {},          {},
        state[15],   true,        layout[0],   geometry[0], geometry[1],
        geometry[2], geometry[3], geometry[4], geometry[5]};
    auto [features, saved] = deepmd_dpa4c_cpu::evaluate(delta, model);
    // The joint readout overwrites features with their cotangent.
    const auto& head = state[state.size() - 3];
    const auto& offset = state[state.size() - 2];
    auto values = derivatives ? deepmd::cpu::graph_fitting_energy_gradient(
                                    features, local, weights, biases, residuals,
                                    head, offset, bias, layout[1],
                                    at::ones({n}, at::kDouble), layout[2])
                              : std::get<0>(deepmd::cpu::graph_fitting(
                                    features, local, weights, biases, residuals,
                                    head, offset, bias, layout[1]));
    values = values.flatten();
    atomic[i].index_copy_(0, rows, values);
    energy[i].copy_(values.sum());
    if (!derivatives) {
      continue;
    }
    auto gradients = deepmd_dpa4c_cpu::pullback(features, saved, delta,
                                                std::move(model), empty, empty);
    auto responses = deepmd::cpu::canonical_edge_force_virial(
        std::get<0>(gradients), delta, offsets, source_offsets, order,
        at::full({1}, n, at::kLong), empty, n, per_atom, index.select(0, 0));
    force[i].index_copy_(0, rows, std::get<0>(responses).to(force.dtype()));
    virial[i].copy_(std::get<2>(responses)[0]);
    if (per_atom) {
      moments[i].index_copy_(0, rows,
                             std::get<1>(responses).to(moments.dtype()));
    }
  }
  const std::map<std::string, at::Tensor> available{
      {"energy", energy},
      {"atom_energy", atomic},
      {"force", force},
      {"virial", virial},
      {"atom_virial", moments},
      {"valid:atom_virial", valid},
      {"valid:atom_energy", valid},
      {"valid:force", valid}};
  Tensors results;
  for (const auto& name : names) {
    TORCH_CHECK(available.count(name), "Unsupported DPA4C output: ", name);
    results.push_back(available.at(name));
  }
  return results;
}

}  // namespace

void deepmd::register_cpu_frames(torch::Library& cpu) {
  cpu.impl("dpa4c_frames", &frames);
}
