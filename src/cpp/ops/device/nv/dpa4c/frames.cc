// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

#include <algorithm>
#include <map>
#include <string_view>

#include "device/nv/graph/frame_graph.h"
#include "device/nv/registration.h"
#include "workspace/local_node_extent.h"

namespace deepmd_dpa4c {
namespace {

using deepmd::graph::FrameGraph;
using Tensors = std::vector<at::Tensor>;
using Stack = std::vector<c10::IValue>;
using Tally = deepmd::LocalNodeExtent::Tally;

// Each scalar projection consumes weights, biases and residual flags in
// layer order, followed by a linear scalar head and its element offsets.
void append_head(Stack& args,
                 Tensors::const_iterator hidden,
                 int64_t depth,
                 const int64_t* residuals,
                 int64_t activation) {
  const auto head = hidden + 2 * depth;
  args.emplace_back(Tensors(hidden, hidden + depth));
  args.emplace_back(Tensors(hidden + depth, head));
  args.emplace_back(std::vector<int64_t>(residuals, residuals + depth));
  args.insert(args.end(), head, head + 3);
  args.emplace_back(activation);
}

void append_charge(Stack& args,
                   const Tensors& inputs,
                   const Tensors& state,
                   Tensors::const_iterator field) {
  TORCH_CHECK(state.end() - field >= 9 && field[0].device().is_cpu() &&
                  field[0].dim() == 1 && field[0].numel() >= 6 &&
                  field[0].is_contiguous() && field[1].device().is_cpu() &&
                  field[1].numel() == 2 && field[1].is_contiguous() &&
                  field[2].sizes() == at::IntArrayRef({1}) &&
                  state.end() - field == 7 + 2 * (field[0].numel() - 5),
              "Invalid CUDA DPA4C charge projection");
  const auto* layout = field[0].const_data_ptr<int64_t>();
  const auto* parameters = field[1].const_data_ptr<double>();
  append_head(args, field + 4, field[0].numel() - 5, layout + 5, layout[4]);
  const auto& positions = inputs[0];
  const auto frames = positions.size(0);
  args.emplace_back(positions.reshape({-1, 3}).to(at::kDouble).contiguous());
  args.emplace_back(field[2].expand({frames}).contiguous());
  // The mesh planner needs the current host cell for every physical frame.
  if (layout[0] && inputs.size() == 3) {
    args.emplace_back(inputs[2].reshape({frames, 9}).to(at::kCPU, at::kDouble));
  } else {
    args.emplace_back();
  }
  const auto communicator = at::zeros({1}, at::kLong);
  args.insert(args.end(), {field[3], communicator, layout[1], layout[2],
                           parameters[0], layout[3], parameters[1]});
}

// The first sixteen tensors are the frozen descriptor operands. Shape and
// launch metadata stay on the host, including the per-block cutoffs. The
// fitting is followed by the optional block records and analytical pair table.
Tensors evaluate(const FrameGraph& graph,
                 const Tensors& inputs,
                 const Tensors& state,
                 Tally tally,
                 const std::vector<std::string>& names) {
  const auto& types = inputs[1];
  const auto dtype = inputs[0].scalar_type();
  const auto* geometry = state[16].const_data_ptr<double>();
  const auto* layout = state[17].const_data_ptr<int64_t>();
  const auto depth = state[17].numel() - 3;
  const auto hidden = state.begin() + 18;
  const auto head = hidden + 2 * depth;
  const auto rows = types.size(0);
  const auto columns = types.size(1);
  const auto& counts = graph.n_node;
  Stack args{graph.vectors,
             graph.source,
             graph.destination_row_ptr,
             graph.source_row_ptr,
             graph.source_order,
             counts,
             counts,
             types.reshape({-1}).contiguous()};
  const bool magnetic = state[14].numel() != 0;
  args.insert(args.end(), state.begin(), state.begin() + 12);
  args.emplace_back(
      magnetic ? inputs.back().reshape({-1, 3}).to(at::kFloat).contiguous()
               : state[12]);
  args.insert(args.end(), state.begin() + 13, state.begin() + 16);
  args.emplace_back(layout[0]);
  args.insert(args.end(), geometry, geometry + 6);
  append_head(args, hidden, depth, layout + 3, layout[1]);
  args.emplace_back(layout[2]);
  const auto cutoffs =
      std::vector<double>(geometry + 6, geometry + state[16].numel());
  const auto& blocks = head[3];
  const auto& pair = head[4];
  const bool coupled = head + 5 != state.end();
  if (coupled) {
    append_charge(args, inputs, state, head + 5);
    args.insert(args.end(), {{}, {}, blocks, {}, {}, cutoffs, pair, {}});
  } else {
    args.insert(args.end(), {pair, {}, blocks, {}, {}, {}, cutoffs, {}});
  }
  const deepmd::LocalNodeExtent extent(counts.data_ptr(), types.numel(), tally);
  const auto name =
      coupled ? "deepmd::dpa4c_canonical_compress_long_range_energy_force"
              : "deepmd::dpa4c_canonical_compress_energy_force";
  auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, "");
  op.callBoxed(&args);
  const auto valid =
      args.back().toTensor().reshape(types.sizes()).to(at::kBool);
  std::map<std::string, at::Tensor> available{
      {"energy", args[0].toTensor().reshape({rows})},
      {"atom_energy", args[1].toTensor().reshape(types.sizes())},
      {"force", args[2].toTensor().reshape({rows, columns, 3})},
      {"virial", args[3].toTensor()},
      {"atom_virial", args[4].toTensor().reshape({rows, columns, 3, 3})},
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
    available.emplace("force_mag", args[5]
                                       .toTensor()
                                       .reshape({rows, columns, 3})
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
  TORCH_CHECK(state.size() >= 25 && state[16].device().is_cpu() &&
                  state[17].device().is_cpu() && state[16].dim() == 1 &&
                  state[16].numel() >= 6 && state[17].dim() == 1 &&
                  state[17].numel() >= 4 && state[16].is_contiguous() &&
                  state[17].is_contiguous() && state[5].size(0) > 1 &&
                  state.size() >= 23 + 2 * (state[17].numel() - 3),
              "Invalid CUDA DPA4C constants");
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
  const auto requested = [&](std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  const auto tally = requested("atom_virial") ? Tally::Atomic
                     : requested("virial")    ? Tally::Global
                     : requested("force") || requested("force_mag")
                         ? Tally::None
                         : Tally::EnergyOnly;
  const double cutoff = state[16].const_data_ptr<double>()[2];
  const bool atomic = tally == Tally::Atomic;
  Tensors geometry;
  if (magnetic) {
    geometry.assign(inputs.begin(), inputs.end() - 1);
  }
  const auto& frames = magnetic ? geometry : inputs;
  const auto graph = external
                         ? deepmd::graph::candidates(frames, cutoff, atomic)
                         : deepmd::graph::neighbors(
                               frames, cutoff, state[5].size(0) - 1, atomic);
  return evaluate(graph, inputs, state, tally, names);
}

}  // namespace

void register_cuda_frames(torch::Library& cuda) {
  cuda.impl("dpa4c_frames", &frames);
}
}  // namespace deepmd_dpa4c
