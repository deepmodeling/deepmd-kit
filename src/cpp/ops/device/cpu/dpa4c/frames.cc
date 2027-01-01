// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

#include <map>

#include "ops/registration.h"

namespace {

using Tensors = std::vector<at::Tensor>;
using Stack = std::vector<c10::IValue>;

// All stages use the CPU operator registrations of this installation. Keep
// the forward record local to its matching pullback, including empty graphs.
Stack run(const char* name, Stack arguments) {
  auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, "");
  op.callBoxed(&arguments);
  return arguments;
}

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
  TORCH_CHECK(state.size() >= 23 && state[16].numel() == 6 &&
                  state[17].dim() == 1 && state[17].numel() >= 3 &&
                  state[16].is_contiguous() && state[17].is_contiguous(),
              "Invalid DPA4C constants");
  const auto* geometry = state[16].const_data_ptr<double>();
  const auto* layout = state[17].const_data_ptr<int64_t>();
  const auto depth = state[17].numel() - 2;
  TORCH_CHECK(state.size() == 21 + 2 * depth, "Invalid fitting layer count");
  const Tensors weights(state.begin() + 18, state.begin() + 18 + depth);
  const Tensors biases(state.begin() + 18 + depth, state.end() - 3);
  const std::vector<int64_t> residuals(layout + 2, layout + 2 + depth);
  const auto& bias = state.back();
  TORCH_CHECK(
      bias.numel() + 1 == state[5].size(0) &&
          types.ge(-1).logical_and(types.lt(bias.numel())).all().item<bool>(),
      "Atom type outside the DPA4C table");
  const auto requested = [&](std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  const bool per_atom = requested("atom_virial");
  const bool derivatives =
      requested("force") || requested("virial") || per_atom;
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
  for (int64_t i = 0; i < types.size(0); ++i) {
    const auto rows = at::nonzero(valid[i]).flatten();
    const auto n = rows.numel();
    if (!n) {
      continue;
    }
    const auto local = types[i].index_select(0, rows);
    auto graph =
        run("deepmd::neighbor_graph", {positions[i].index_select(0, rows),
                                       periodic ? inputs[2][i] : empty,
                                       periodic, geometry[2], at::kFloat});
    const auto& index = graph[0];
    const auto& delta = graph[1];
    const auto& offsets = graph[3];
    const auto& order = graph[4];
    const auto& source_offsets = graph[5];
    Stack descriptor{delta, index, graph[2], empty, offsets, local};
    descriptor.insert(descriptor.end(), state.begin(), state.begin() + 16);
    descriptor.emplace_back(true);
    descriptor.emplace_back(layout[0]);
    descriptor.insert(descriptor.end(), geometry, geometry + 6);
    descriptor.emplace_back();
    auto output = run("deepmd::dpa4c_graph_compress", descriptor);
    // This is the only reader of the features. The fitting writes its
    // feature cotangent into the same tensor after evaluating the energy.
    Stack head{output[0],
               local,
               weights,
               biases,
               residuals,
               state[state.size() - 3],
               state[state.size() - 2],
               bias,
               layout[1]};
    if (derivatives) {
      head.emplace_back(at::ones({n}, at::kDouble));
      head.emplace_back(0);
    }
    auto fitted = run(derivatives ? "deepmd::graph_fitting_energy_gradient"
                                  : "deepmd::graph_fitting",
                      std::move(head));
    const auto values = fitted[0].toTensor().flatten();
    atomic[i].index_copy_(0, rows, values);
    energy[i].copy_(values.sum());
    if (!derivatives) {
      continue;
    }
    descriptor.insert(descriptor.begin(), output.begin(), output.end());
    descriptor.insert(descriptor.end() - 1, {empty, empty});
    auto gradients =
        run("deepmd::dpa4c_graph_compress_backward", std::move(descriptor));
    auto responses = run("deepmd::canonical_edge_force_virial",
                         {gradients[0], delta, offsets, source_offsets, order,
                          at::full({1}, n, at::kLong), empty, n, per_atom,
                          index.toTensor().select(0, 0)});
    force[i].index_copy_(0, rows, responses[0].toTensor().to(force.dtype()));
    virial[i].copy_(responses[2].toTensor()[0]);
    if (per_atom) {
      moments[i].index_copy_(0, rows,
                             responses[1].toTensor().to(moments.dtype()));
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
