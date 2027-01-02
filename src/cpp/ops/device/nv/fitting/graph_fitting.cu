// SPDX-License-Identifier: LGPL-3.0-or-later
//
// CUDA fitting on the flat node axis. For an elementwise activation the
// forward pass and its input cotangent are
//   pre_l    = h_{l-1} @ W_l
//   h_l      = act(pre_l + b_l) + residual_l * h_{l-1}
//   e        = h_last @ w_head + b_head + bias_atom_e[atype]
//   dh_last  = d_e * w_head^T
//   dpre_l   = dh_l * act'(pre_l + b_l)
//   dh_{l-1} = dpre_l @ W_l^T + residual_l * dh_l
// where the input to layer zero is x. Only square layers can add a residual.
// The head bias stays on the device to avoid reading a value during tracing.
//
// The per-layer GEMMs save pre_l for a separate backward. The backward
// forms dpre_l when staging its input, or in the preceding epilogue when
// several column tiles would otherwise repeat the work. Given a seed at
// inference time, a fused kernel can instead carry a panel of rows through
// all layers and the pullback in a single launch.
//
// Each SIMT contraction uses FP32 FMAs in ascending order without TF32 or
// split-K reductions. Both routes use the same 32-channel butterfly and
// ascending group sum for the head. The two-layer SwiGLU network uses its
// own panel and tile kernels, both carrying the FP32 sum residual between
// eight-term fragments. These orders are independent of the run boundaries.

#include "routes.cuh"

namespace deepmd {

FittingRuns::FittingRuns(cudaStream_t stream,
                         const FittingNetwork& fitting,
                         long run,
                         long node_count,
                         std::optional<std::vector<int64_t>> table,
                         const torch::TensorOptions& f32,
                         Derivative derivative)
    : FittingRuns(stream,
                  fitting,
                  fitting_chunk_plan(fitting,
                                     node_count,
                                     run,
                                     table ? c10::ArrayRef<int64_t>(*table)
                                           : c10::ArrayRef<int64_t>{},
                                     derivative != Derivative::None),
                  f32,
                  derivative) {}

FittingRuns::FittingRuns(cudaStream_t stream,
                         const FittingNetwork& fitting,
                         FittingChunkPlan chunks,
                         const torch::TensorOptions& f32,
                         Derivative derivative)
    : parameters_(bind_parameters(fitting)),
      chunks_(chunks),
      scratch_(layer_scratch(parameters_,
                             chunks.per_layer_nodes(),
                             chunks.tail_route == kFittingPerLayer &&
                                     chunks.full_route == kFittingPerLayer
                                 ? chunks.tail
                                 : 0,
                             f32)) {
  if (!chunks.nodes) {
    return;
  }
  const auto& plan = fitting.plan;
  const bool gradients = derivative != Derivative::None;
  if (chunks.full_route != kFittingPerLayer ||
      chunks.tail_route != kFittingPerLayer) {
    fused_ = fused_parameters(parameters_, fitting.ws);
    if (gradients) {
      transposed_ =
          bind_transposes(stream, fused_, plan.width_max, f32, fitting.wt);
    }
  }

  // Per-layer pullbacks read only saved projections. Activation and
  // cotangent slots therefore have disjoint lifetimes.
  // A fused run consumes its saved projections immediately. When only the
  // final run needs a deferred pullback it can reuse that same storage.
  if (derivative == Derivative::Deferred &&
      chunks.full_route == kFittingPerLayer) {
    // All projection widths are multiples of four, so each run starts
    // on a 16-byte boundary even with a short final run.
    saved_stride_ = plan.saved_width();
  }
  const long elements = saved_stride_
                            ? chunks.nodes * saved_stride_
                            : fitting_workspace(plan, chunks, gradients);
  if (elements) {
    saved_ = torch::empty({elements}, f32);
  }
}

float* FittingRuns::saved(long begin) const {
  return saved_.defined() ? saved_.data_ptr<float>() + begin * saved_stride_
                          : nullptr;
}

void FittingRuns::forward(cudaStream_t stream,
                          long begin,
                          long count,
                          const float* x,
                          float* d_x,
                          long width,
                          const long* node_type,
                          const double* seed,
                          double* output,
                          long input_stride) const {
  const long stride = input_stride >= 0 ? input_stride : width;
  const auto route = chunks_.route_for(count);
  if (route == kFittingPerLayer) {
    fitting_forward_range(stream, parameters_, x, stride, node_type, count,
                          d_x ? saved(begin) : nullptr, scratch_.slot, output);
    return;
  }
  auto p = fused_;
  p.x = x;
  p.atype = node_type;
  p.d_e = seed;
  p.saved = saved(begin);
  p.e = output;
  p.d_x = d_x;
  p.nodes = count;
  p.din_stride = stride;
  const auto& plan = parameters_.plan;
  if (plan.gated()) {
    C10_CUDA_CHECK(launch_swiglu(stream, p, plan.hidden_width(), route));
    return;
  }
  with_fused_route(plan.width_max, count, route, [&](auto shape) {
    using S = decltype(shape);
    dispatch_fitting_activation(parameters_.act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      const auto kernel = d_x ? fused_network_kernel<S, kAct, true>
                              : fused_network_kernel<S, kAct, false>;
      cudaLaunchAttribute cluster;
      const cudaLaunchConfig_t config =
          fused_launch_config<S>(ceil_div(count, S::rows), stream, &cluster);
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p));
    });
  });
}

void FittingRuns::backward(cudaStream_t stream,
                           long begin,
                           long count,
                           const double* seed,
                           float* d_x,
                           long input_stride) const {
  if (d_x && chunks_.route_for(count) == kFittingPerLayer) {
    const long stride =
        input_stride >= 0 ? input_stride : parameters_.layers.front().din;
    fitting_backward_range(stream, parameters_, seed, saved(begin), count,
                           scratch_.slot, d_x, stride);
  }
}

}  // namespace deepmd

namespace {

// Forward: per-atom energy (fp64 (N, 1)) plus the flat saved buffer of the
// layer pre-activations -- chunk l a contiguous (N, width_l) sheet. The
// activations themselves stay in a forward-only ping-pong.
std::tuple<torch::Tensor, torch::Tensor> graph_fitting(
    torch::Tensor x,
    torch::Tensor atype,
    std::vector<torch::Tensor> ws,
    std::vector<torch::Tensor> bs,
    std::vector<int64_t> resnets,
    torch::Tensor w_head,
    torch::Tensor b_head,
    torch::Tensor bias_atom_e,
    int64_t act) {
  const auto plan = fitting_layer_plan(ws, act);
  check_fitting_inputs("graph_fitting", x, atype, ws, torch::kCUDA);
  const c10::cuda::CUDAGuard device_guard(x.device());
  const FittingNetwork fitting{plan,   ws,     std::nullopt, bs, resnets,
                               w_head, b_head, bias_atom_e,  act};
  const auto params = bind_parameters(fitting);
  const long nodes = x.size(0);
  auto saved = torch::empty({nodes * plan.saved_width()}, x.options());
  auto e = torch::empty({nodes, 1}, x.options().dtype(torch::kFloat64));
  if (nodes == 0) {
    return {e, saved};
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (plan.gated()) {
    // A separate backward consumes both value/gate sheets.
    auto p = fused_parameters(params, ws);
    p.x = x.const_data_ptr<float>();
    p.atype = atype.const_data_ptr<long>();
    p.nodes = nodes;
    p.saved = saved.data_ptr<float>();
    p.e = e.data_ptr<double>();
    const int width = plan.hidden_width();
    launch_swiglu_panels(stream, p, width, swiglu_rule(nodes, width, false));
    FITTING_CHECK_LAUNCH("graph_fitting SwiGLU forward");
  } else {
    auto scratch = layer_scratch(params, nodes, 0, x.options());
    fitting_forward_range(stream, params, x.const_data_ptr<float>(), x.size(1),
                          atype.const_data_ptr<long>(), nodes,
                          saved.data_ptr<float>(), scratch.slot,
                          e.data_ptr<double>());
  }
  return {e, saved};
}

torch::Tensor graph_fitting_backward(torch::Tensor d_e,
                                     torch::Tensor saved,
                                     std::vector<torch::Tensor> ws,
                                     std::vector<torch::Tensor> bs,
                                     std::vector<int64_t> resnets,
                                     torch::Tensor w_head,
                                     int64_t act) {
  const auto plan = fitting_layer_plan(ws, act);
  const long nodes = fitting_backward_nodes(plan, saved, d_e, torch::kCUDA);
  TORCH_CHECK(d_e.scalar_type() == torch::kFloat64 && aligned_parameter(saved),
              "Expected fp64 energy cotangents and a 16-byte aligned saved ",
              "fitting buffer");
  const c10::cuda::CUDAGuard device_guard(saved.device());
  const auto params = bind_parameters(plan, ws, bs, resnets, w_head, act);
  const long width = ws.front().size(0);
  auto d_x = torch::empty({nodes, width}, saved.options());
  if (!nodes) {
    return d_x;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto seed = d_e.contiguous();
  if (plan.gated()) {
    auto p = fused_parameters(params, ws);
    auto transposed = bind_transposes(stream, p, plan.width_max,
                                      saved.options(), std::nullopt);
    p.d_e = seed.const_data_ptr<double>();
    p.saved = saved.data_ptr<float>();
    p.nodes = nodes;
    p.d_x = d_x.data_ptr<float>();
    C10_CUDA_CHECK(
        launch_swiglu(stream, p, plan.hidden_width(), kFittingRules));
  } else {
    // The seed layer forms its cotangent while staging the activation.
    auto scratch = layer_scratch(params, nodes, 0, saved.options(), false);
    fitting_backward_range(stream, params, seed.const_data_ptr<double>(),
                           saved.const_data_ptr<float>(), nodes, scratch.slot,
                           d_x.data_ptr<float>(), width);
  }
  return d_x;
}

// The ownership mask supplies the seed before inference. Each run consumes
// its descriptor rows before replacing them with their input cotangents.
torch::Tensor fitting_energy_gradient(torch::Tensor x,
                                      torch::Tensor atype,
                                      std::vector<torch::Tensor> ws,
                                      std::vector<torch::Tensor> bs,
                                      std::vector<int64_t> resnets,
                                      torch::Tensor w_head,
                                      torch::Tensor b_head,
                                      torch::Tensor bias_atom_e,
                                      int64_t act,
                                      torch::Tensor seed,
                                      int64_t tile,
                                      const torch::Tensor& packed,
                                      const std::vector<int64_t>& routes) {
  const auto plan = fitting_layer_plan(ws, act);
  check_fitting_inputs("graph_fitting_energy_gradient", x, atype, ws,
                       torch::kCUDA);
  const c10::cuda::CUDAGuard device_guard(x.device());
  const long nodes = x.size(0);
  auto e = torch::empty({nodes, 1}, x.options().dtype(torch::kFloat64));
  TORCH_CHECK(seed.numel() == nodes && seed.scalar_type() == torch::kFloat64 &&
                  seed.device() == x.device(),
              "Expected one fp64 seed per fitting node on ", x.device());
  // An empty standalone transpose requests live weights. An explicit
  // transpose in a whole-model weight list must contain all its sheets.
  std::optional<torch::Tensor> wt;
  if (packed.defined() && packed.numel()) {
    wt = packed;
  }
  const FittingNetwork fitting{plan,   ws,     wt,          bs, resnets,
                               w_head, b_head, bias_atom_e, act};
  const long run = tile > 0 ? std::min<long>(tile, nodes) : nodes;
  FittingChunkPlan chunks;
  if (!nodes) {
    bind_parameters(fitting);
    return e;
  }
  const auto seed_c = seed.contiguous();
  if (plan.gated() || !routes.empty()) {
    chunks = fitting_chunk_plan(fitting, nodes, run, routes, true,
                                aligned_parameter(x));
  } else {
    // A standalone elementwise network decides once whether to fuse.
    // The tail still chooses a kernel shape for its actual row count.
    const FusedVariant variant{act, true};
    const auto route = fitting_route(plan, ws, run, {}, variant).launch;
    chunks = {nodes, run, nodes % run, route, route};
    if (chunks.tail && route > 0) {
      chunks.tail_route =
          default_fused_route(plan.width_max, chunks.tail, variant, true);
    }
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const FittingRuns runs(stream, fitting, chunks, x.options(),
                         FittingRuns::Derivative::Immediate);
  const long width = x.size(1);
  auto* descriptor = x.data_ptr<float>();
  const auto* types = atype.const_data_ptr<long>();
  const auto* seeds = seed_c.const_data_ptr<double>();
  auto* energy = e.data_ptr<double>();
  for (long begin = 0; begin < nodes; begin += run) {
    const long count = std::min(run, nodes - begin);
    auto* rows = descriptor + begin * width;
    runs.output_and_cotangent(stream, begin, count, rows, rows, width,
                              types + begin, seeds + begin, energy + begin);
  }
  return e;
}

torch::Tensor graph_fitting_energy_gradient(torch::Tensor x,
                                            torch::Tensor atype,
                                            std::vector<torch::Tensor> ws,
                                            std::vector<torch::Tensor> bs,
                                            std::vector<int64_t> resnets,
                                            torch::Tensor w_head,
                                            torch::Tensor b_head,
                                            torch::Tensor bias_atom_e,
                                            int64_t act,
                                            torch::Tensor seed,
                                            int64_t tile) {
  return fitting_energy_gradient(x, atype, std::move(ws), std::move(bs),
                                 std::move(resnets), w_head, b_head,
                                 bias_atom_e, act, seed, tile, {}, {});
}

// The freeze-time tuner queries candidate launches and the device fingerprint.

/// The fingerprint that a fitting-route table measured on the device carries.
std::vector<int64_t> graph_fitting_route_fingerprint(int64_t device) {
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  const auto fingerprint = device_fingerprint();
  return {fingerprint.begin(), fingerprint.end()};
}

/// Fused routes that a measurement compares, in dispatch order. A SwiGLU
/// input with a partial float4 at the end of each row admits only panels.
std::vector<int64_t> graph_fitting_route_choices(
    int64_t device,
    const std::vector<torch::Tensor>& ws,
    int64_t run_nodes,
    int64_t act) {
  const auto plan = fitting_layer_plan(ws, act);
  if (!fused_network_eligible(plan, ws)) {
    return {};
  }
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  const long width = plan.hidden_width();
  if (plan.gated()) {
    const long din = ws.front().size(0);
    std::vector<int64_t> rows;
    const auto append = [&](auto shape) {
      rows.push_back(decltype(shape)::rows);
      return false;
    };
    visit_shapes(SwiGLUPanels{}, append);
    if (din % 4 == 0) {
      visit_shapes(SwiGLUTiles{}, append);
    }
    return rows;
  }
  const long sms = fitting_sm_count();
  std::vector<int64_t> keys;
  visit_compared_shapes(width, ceil_div(run_nodes, 32) <= sms, [&](auto shape) {
    using S = decltype(shape);
    if (fused_capacity<S>({act, true}).template runs<S>(run_nodes)) {
      keys.push_back(S::key);
    }
    return false;
  });
  return keys;
}

/// The route for a joint energy and gradient evaluation with aligned storage.
int64_t graph_fitting_route_rule(std::vector<torch::Tensor> ws,
                                 int64_t run_nodes,
                                 int64_t act) {
  TORCH_CHECK(!ws.empty() && ws[0].is_cuda(),
              "graph_fitting_route_rule: the weights must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(ws[0].device());
  return fitting_route(fitting_layer_plan(ws, act), ws, run_nodes, {},
                       {act, true})
      .launch;
}

/// The route that the fused energy-force operator takes for the
/// network ``ws`` on a run of ``run_nodes`` nodes under the fitting-route
/// table ``table`` (fitting_route): kFittingPerLayer, kFittingRules or the key
/// of a fused shape.
int64_t graph_fitting_route_resolve(std::vector<torch::Tensor> ws,
                                    int64_t run_nodes,
                                    std::vector<int64_t> table,
                                    int64_t act) {
  TORCH_CHECK(!ws.empty() && ws[0].is_cuda(),
              "graph_fitting_route_resolve: the weights must be CUDA tensors");
  const c10::cuda::CUDAGuard device_guard(ws[0].device());
  return fitting_route(fitting_layer_plan(ws, act), ws, run_nodes, table,
                       {act, true})
      .choice;
}

/// Inclusive upper bounds of the run sizes sampled at freeze time. SwiGLU
/// samples the panel and tile transitions and extends its final interval.
/// For elementwise activations the bands separate rule changes and
/// estimated wave boundaries up to max_nodes. The tuner samples both ends
/// of each band to account for the fill of the final wave.
std::vector<int64_t> graph_fitting_route_bands(int64_t device,
                                               int64_t width,
                                               int64_t din,
                                               int64_t max_nodes,
                                               int64_t act) {
  const c10::cuda::CUDAGuard device_guard(
      static_cast<c10::DeviceIndex>(device));
  TORCH_CHECK(width > 0 && din > 0,
              "Fitting route bands require positive hidden and input widths");
  const int64_t sms = fitting_sm_count();
  std::set<int64_t> bounds;
  const auto add = [&](int64_t nodes) {
    if (nodes >= 1) {
      bounds.insert(std::min(nodes, max_nodes));
    }
  };
  if (act == kFittingSwiGLU) {
    for (const int panels : {1, 2, 4, 8}) {
      add(panels * sms);
    }
    const auto limit = small_tile_limit<SwiGLUShort>(sms, width);
    if (din % 4 == 0 && limit > 2 * sms) {
      add(limit);
      add(2 * limit);
    }
    return {bounds.begin(), bounds.end()};
  }
  const int64_t latency_nodes = 32 * sms;
  add(latency_nodes);
  visit_compared_shapes(width, true, [&](auto shape) {
    using S = decltype(shape);
    const FusedCapacity capacity = fused_capacity<S>({act, true});
    if constexpr (S::cluster > 1) {
      add(std::min<int64_t>(capacity.resident * S::rows, latency_nodes));
    } else {
      add(32 * (ceil_div(S::serve_quarters * sms, 4) - 1));
    }
    return false;
  });
  visit_compared_shapes(width, false, [&](auto shape) {
    using S = decltype(shape);
    const int64_t panels = fused_capacity<S>({act, true}).resident * sms;
    if constexpr (std::is_same_v<S, FusedShapes<96>::WidePanels>) {
      add(two_wide_waves(panels) - 1);
    }
    const int64_t wave = panels * S::rows;
    for (int64_t nodes = wave; wave > 0 && nodes < max_nodes; nodes += wave) {
      if (nodes > latency_nodes) {
        add(nodes);
      }
    }
    return false;
  });
  // The per-layer kernels take the small tile up to the run size at which its
  // grid reaches four and a half CTAs per multiprocessor (dispatch_tile), and
  // the large tile beyond it, on each GEMM of the network.
  for (const int64_t columns : {width, din}) {
    const int64_t small_limit = small_tile_limit<SmallTile>(sms, columns);
    add(small_limit);
    const auto add_tile_waves = [&](auto tile, int64_t from, int64_t to) {
      using Tile = decltype(tile);
      const int64_t wave = static_cast<int64_t>(tile_resident<Tile>()) * sms;
      const int64_t tiles = ceil_div(columns, Tile::cols);
      for (int64_t waves = 1; wave > 0; ++waves) {
        const int64_t nodes = Tile::rows * (waves * wave / tiles);
        if (nodes >= to) {
          break;
        }
        if (nodes > from) {
          add(nodes);
        }
      }
    };
    add_tile_waves(SmallTile{}, 0, small_limit);
    add_tile_waves(LargeTile{}, small_limit, max_nodes);
  }
  bounds.insert(max_nodes);
  return {bounds.begin(), bounds.end()};
}

}  // namespace

void deepmd::register_cuda_fitting(torch::Library& definitions,
                                   torch::Library& cuda) {
  definitions.def(
      "graph_fitting_energy_gradient.routed(Tensor(a!) x, Tensor atype, "
      "Tensor[] ws, Tensor[] bs, int[] resnets, Tensor w_head, Tensor b_head, "
      "Tensor bias_atom_e, int act, Tensor seed, int tile, Tensor packed, "
      "int[] routes) -> Tensor");
  cuda.impl("graph_fitting_energy_gradient.routed", &fitting_energy_gradient);
  cuda.impl("graph_fitting", &graph_fitting);
  cuda.impl("graph_fitting_backward", &graph_fitting_backward);
  cuda.impl("graph_fitting_energy_gradient", &graph_fitting_energy_gradient);
  definitions.def("graph_fitting_route_fingerprint(int device) -> int[]",
                  &graph_fitting_route_fingerprint);
  definitions.def(
      "graph_fitting_route_choices(int device, Tensor[] ws, int run_nodes, "
      "int act=0) -> int[]",
      &graph_fitting_route_choices);
  definitions.def(
      "graph_fitting_route_bands(int device, int width, int din, "
      "int max_nodes, int act=0) -> int[]",
      &graph_fitting_route_bands);
  definitions.def(
      "graph_fitting_route_rule(Tensor[] ws, int run_nodes, int act=0) -> int");
  cuda.impl("graph_fitting_route_rule", &graph_fitting_route_rule);
  definitions.def(
      "graph_fitting_route_resolve(Tensor[] ws, int run_nodes, int[] table, "
      "int act=0) -> int");
  cuda.impl("graph_fitting_route_resolve", &graph_fitting_route_resolve);
}
