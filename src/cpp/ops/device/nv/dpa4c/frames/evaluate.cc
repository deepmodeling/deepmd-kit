// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <torch/library.h>

#include <algorithm>
#include <map>
#include <string_view>

#include "device/nv/graph/neighbors/frame_graph.h"
#include "device/nv/registration/operators.h"
#include "dpa4c/frames.h"
#include "energy_force.h"

namespace deepmd_dpa4c {
namespace {

using deepmd::graph::FrameGraph;
using Tensors = std::vector<at::Tensor>;
using deepmd::Tally;
namespace lr = deepmd::long_range;

// Both projections carry one matrix and bias per hidden layer. The optional
// last weight is a flat buffer of all padded backward sheets.
struct Projection {
  Tensors::const_iterator weights, biases, head;
  const int64_t* layout;

  lr::ChargeHead parameters() const {
    const auto* residuals = layout + 2;
    return {{weights, biases},
            {biases, head},
            {residuals, residuals + (head - biases)},
            head[0],
            head[1],
            head[2],
            layout[0]};
  }
};

Projection projection(Tensors::const_iterator first,
                      Tensors::const_iterator end) {
  TORCH_CHECK(first != end && first->device().is_cpu() && first->dim() == 1 &&
                  first->numel() >= 3 && first->is_contiguous(),
              "Invalid CUDA DPA4C projection layout");
  const auto* layout = first->const_data_ptr<int64_t>();
  const auto depth = first->numel() - 2;
  const auto matrices = layout[1];
  TORCH_CHECK((matrices == depth || matrices == depth + 1) &&
                  end - first >= 4 + matrices + depth,
              "Invalid CUDA DPA4C projection dimensions");
  const auto weights = first + 1;
  const auto biases = weights + matrices;
  return {weights, biases, biases + depth, layout};
}

struct Readout {
  Projection energy;
  Tensors::const_iterator field;
  std::optional<Projection> charge;
};

Readout readout(const Tensors& state) {
  check_frame_constants(state);
  TORCH_CHECK(state[17].numel() == 2, "Invalid CUDA DPA4C frame layout");
  const auto energy = projection(state.begin() + 18, state.end());
  TORCH_CHECK(state.end() - energy.head >= 5, "Invalid CUDA DPA4C constants");
  const auto field = energy.head + 5;
  if (field == state.end()) {
    return {energy, field, {}};
  }
  TORCH_CHECK(state.end() - field >= 5 && field[0].device().is_cpu() &&
                  field[0].dim() == 1 && field[0].numel() == 4 &&
                  field[0].is_contiguous() && field[1].device().is_cpu() &&
                  field[1].numel() == 2 && field[1].is_contiguous() &&
                  field[2].sizes() == at::IntArrayRef({1}),
              "Invalid CUDA DPA4C charge field");
  const auto charge = projection(field + 4, state.end());
  TORCH_CHECK(state.end() - charge.head == 3,
              "Invalid CUDA DPA4C charge projection");
  return {energy, field, charge};
}

// The first sixteen tensors are the frozen descriptor operands. Shape and
// launch metadata stay on the host, including the per-block cutoffs. The
// fitting is followed by the optional block records and analytical pair table.
Tensors evaluate(const FrameGraph& graph,
                 const Tensors& inputs,
                 const Tensors& state,
                 const Readout& readout,
                 const at::Tensor& cell,
                 Tally tally,
                 const std::vector<std::string>& names) {
  const auto& types = inputs[1];
  const auto dtype = inputs[0].scalar_type();
  const auto* geometry = state[16].const_data_ptr<double>();
  const auto* layout = state[17].const_data_ptr<int64_t>();
  const auto head = readout.energy.head;
  const auto field = readout.field;
  const auto rows = types.size(0);
  const auto columns = types.size(1);
  const auto& counts = graph.n_node;
  const bool magnetic = state[14].numel() != 0;
  const auto spin =
      magnetic ? inputs.back().reshape({-1, 3}).to(at::kFloat).contiguous()
               : state[12];
  Payload payload{graph.source,
                  {},
                  {},
                  graph.destination_row_ptr,
                  types.reshape({-1}).contiguous(),
                  state[0],
                  state[1],
                  state[2],
                  state[3],
                  state[4],
                  state[5],
                  state[6],
                  state[7],
                  state[8],
                  state[9],
                  state[10],
                  state[11],
                  spin,
                  state[13],
                  state[14],
                  state[15],
                  true,
                  layout[0],
                  geometry[0],
                  geometry[1],
                  geometry[2],
                  geometry[3],
                  geometry[4],
                  geometry[5]};
  auto energy = readout.energy.parameters();
  const auto evaluate_head = [&](ChargeEvaluation* charge) {
    return evaluate_energy_force(
        "dpa4c_frames", graph.vectors, std::move(payload), graph.source_row_ptr,
        graph.source_order, counts, counts, energy.ws, energy.bs,
        energy.resnets, energy.w_head, energy.b_head, energy.bias, energy.act,
        layout[1], head[4], {}, head[3], {}, {}, {},
        std::vector<double>(geometry + 6, geometry + state[16].numel()), charge,
        tally);
  };
  EnergyOutputs output;
  if (field == state.end()) {
    output = evaluate_head(nullptr);
  } else {
    const auto* config = field[0].const_data_ptr<int64_t>();
    const auto* parameters = field[1].const_data_ptr<double>();
    auto projection = readout.charge->parameters();
    const auto total = field[2].expand({rows}).contiguous();
    const lr::ChargeInteraction interaction{
        total,     field[3],      config[1],    config[2],
        config[3], parameters[1], parameters[0]};
    const auto positions =
        inputs[0].reshape({-1, 3}).to(at::kDouble).contiguous();
    std::optional<Tensor> box;
    if (config[0] && cell.defined()) {
      box = cell.reshape({rows, 9}).to(at::kCPU, at::kDouble);
    }
    const auto communicator = at::zeros({1}, at::kLong);
    ChargeEvaluation charge{projection, interaction,  positions,
                            box,        communicator, {}};
    output = evaluate_head(&charge);
  }
  const auto valid = output.mask.reshape(types.sizes()).to(at::kBool);
  std::map<std::string, at::Tensor> available{
      {"energy", output.energy.reshape({rows})},
      {"atom_energy", output.atom_energy.reshape(types.sizes())},
      {"force", output.force.reshape({rows, columns, 3})},
      {"virial", output.virial},
      {"atom_virial", output.atom_virial.reshape({rows, columns, 3, 3})},
      {"valid:atom_energy", valid},
      {"valid:atom_virial", valid},
      {"valid:force", valid}};
  if (magnetic) {
    // The second column of the frozen type record is the spin activity.
    // The padding row cannot supply a physical magnetic force.
    const auto active = state[14]
                            .select(1, 1)
                            .index_select(0, types.reshape({-1}).clamp_min(0))
                            .reshape(types.sizes());
    available.emplace("force_mag", output.force_mag.reshape({rows, columns, 3})
                                       .to(inputs.back().scalar_type()));
    available.emplace("valid:force_mag", active.ne(0).logical_and(valid));
  }
  Tensors results;
  for (const auto& name : names) {
    TORCH_CHECK(available.count(name), "Unsupported DPA4C output: ", name);
    const auto& value = available.at(name);
    results.push_back(name == "force" || name == "virial" ||
                              name == "atom_virial"
                          ? value.to(dtype)
                          : value);
  }
  return results;
}

Tensors frames(const Tensors& inputs,
               const Tensors& state,
               const std::vector<std::string>& names) {
  TORCH_CHECK(inputs.size() >= 2, "Expected positions and atom types");
  const auto& positions = inputs[0];
  const auto& types = inputs[1];
  TORCH_CHECK(positions.is_cuda() && positions.dim() == 3 &&
                  positions.size(2) == 3 && types.numel() &&
                  types.sizes() == positions.sizes().slice(0, 2) &&
                  types.scalar_type() == at::kLong &&
                  types.device() == positions.device(),
              "Invalid DPA4C frame layout");
  const auto heads = readout(state);
  const bool magnetic = state[14].numel() != 0;
  if (magnetic) {
    const auto& spin = inputs.back();
    TORCH_CHECK(spin.sizes() == positions.sizes() && spin.is_floating_point() &&
                    spin.device() == positions.device(),
                "Expected one three-component spin per atom");
  }
  const auto count = inputs.size() - magnetic;
  const bool external = count == 5 || count == 6;
  TORCH_CHECK(count == 2 || count == 3 || external,
              "Expected positions and atom types, optionally followed by a "
              "cell and candidate offsets, sources and shifts");
  const auto tally = requested_tally(names);
  const double cutoff = state[16].const_data_ptr<double>()[2];
  const bool atomic = tally == Tally::Atomic;
  const auto cell = count == 3 || count == 6 ? inputs[2] : at::Tensor{};
  const bool convert_cell =
      cell.defined() &&
      (cell.is_cpu() || cell.scalar_type() != positions.scalar_type());
  Tensors geometry;
  if (magnetic || convert_cell) {
    geometry.assign(inputs.begin(), inputs.begin() + count);
    if (convert_cell) {
      // Only local image selection uses the coordinate precision. The mesh
      // reads the original cell, including during CUDA graph replay.
      geometry[2] = cell.to(positions.device(), positions.scalar_type(), true);
    }
  }
  const auto& frames = geometry.empty() ? inputs : geometry;
  const auto graph = external
                         ? deepmd::graph::candidates(frames, cutoff, atomic)
                         : deepmd::graph::neighbors(
                               frames, cutoff, state[5].size(0) - 1, atomic);
  return evaluate(graph, inputs, state, heads, cell, tally, names);
}

}  // namespace

std::optional<ChargeMesh> charge_mesh(const Tensors& state) {
  const auto field = readout(state).field;
  if (field == state.end() || !field[0].const_data_ptr<int64_t>()[0]) {
    return {};
  }
  return ChargeMesh{field[1].const_data_ptr<double>()[1],
                    field[0].const_data_ptr<int64_t>()[3]};
}

void register_cuda_frames(torch::Library& cuda) {
  cuda.impl("dpa4c_frames", &frames);
}
}  // namespace deepmd_dpa4c
