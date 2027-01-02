// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "fused.cuh"

namespace {

// ---------------------------------------------------------------------------
// Launch.
// ---------------------------------------------------------------------------

/// Use small tiles for grids of up to four and a half CTAs per SM.
long small_tile_capacity(long sms) { return 9 * sms / 2; }

/// Last run size whose complete grid fits the small-tile budget.
template <class Tile>
long small_tile_limit(long sms, long width) {
  return Tile::rows * (small_tile_capacity(sms) / ceil_div(width, Tile::cols));
}

template <typename Fn>
void dispatch_tile(long nodes, int width, Fn&& launch) {
  const long sms = deepmd::current_device_caps().sm_count;
  if (SmallTile::blocks(nodes, width) <= small_tile_capacity(sms)) {
    launch(SmallTile{});
  } else {
    launch(LargeTile{});
  }
}

template <class... Shapes>
struct ShapeList {};

/// Call ``visit`` with the shapes of a list in order until it returns true;
/// returns whether it did.
template <typename Fn, class... Shapes>
bool visit_shapes(ShapeList<Shapes...>, [[maybe_unused]] Fn&& visit) {
  return (visit(Shapes{}) || ...);
}

template <int Rows>
struct SwiGLUPanel {
  static constexpr int rows = Rows;
};

using SwiGLUPanels = ShapeList<SwiGLUPanel<1>, SwiGLUPanel<2>, SwiGLUPanel<4>>;
using SwiGLUTiles = ShapeList<SwiGLUShort, SwiGLUTall>;

template <class List>
bool supports_swiglu_rows(List shapes, int64_t route) {
  return visit_shapes(
      shapes, [&](auto shape) { return decltype(shape)::rows == route; });
}

/// The tiled pullback produces one column per hidden channel, half the
/// number of columns of the value/gate projection.
int64_t swiglu_rule(long nodes, int width, bool tiled) {
  const long sms = deepmd::current_device_caps().sm_count;
  if (nodes <= sms) {
    return 1;
  }
  if (nodes <= 2 * sms) {
    return 2;
  }
  if (!tiled) {
    return 4;
  }
  return SwiGLUShort::blocks(nodes, width) <= small_tile_capacity(sms)
             ? SwiGLUShort::rows
             : SwiGLUTall::rows;
}

template <class Tile>
void launch_swiglu_tiles(cudaStream_t stream,
                         const FusedNetwork& p,
                         int width) {
  const unsigned forward = Tile::blocks(p.nodes, 2 * width);
  swiglu_projection<Tile, 0, false>
      <<<forward, Tile::threads, 0, stream>>>(p, width);
  swiglu_projection<Tile, 1, false>
      <<<forward, Tile::threads, 0, stream>>>(p, width);
  swiglu_head<<<p.nodes, kSwiGLUThreads, 0, stream>>>(p, width);
  if (!p.d_x) {
    return;
  }
  swiglu_projection<Tile, 1, true>
      <<<Tile::blocks(p.nodes, width), Tile::threads, 0, stream>>>(p, width);
  swiglu_projection<Tile, 0, true>
      <<<Tile::blocks(p.nodes, p.din), Tile::threads, 0, stream>>>(p, width);
}

void launch_swiglu_panels(cudaStream_t stream,
                          const FusedNetwork& p,
                          int width,
                          int64_t route) {
  const bool launched = visit_shapes(SwiGLUPanels{}, [&](auto shape) {
    constexpr int r = decltype(shape)::rows;
    if (route != r) {
      return false;
    }
    const int sheets = p.d_x ? 3 : 1;
    swiglu_network<r><<<ceil_div(p.nodes, r), kSwiGLUThreads,
                        sheets * r * width * sizeof(float), stream>>>(p, width);
    return true;
  });
  TORCH_INTERNAL_ASSERT(launched);
}

cudaError_t launch_swiglu(cudaStream_t stream,
                          const FusedNetwork& p,
                          int width,
                          int64_t route) {
  // A tiled projection requires complete quads of descriptor features.
  // A separate pullback has no input and uses panels over the saved state.
  const bool tiled = p.x && p.din % 4 == 0 && aligned_rows(p.x, p.din_stride) &&
                     aligned_rows(p.d_x, p.din_stride) &&
                     reinterpret_cast<std::uintptr_t>(p.wt[0]) % 16 == 0;
  if (route == kFittingRules) {
    route = swiglu_rule(p.nodes, width, tiled);
  }
  if (tiled && visit_shapes(SwiGLUTiles{}, [&](auto shape) {
        using Tile = decltype(shape);
        if (route != Tile::rows) {
          return false;
        }
        launch_swiglu_tiles<Tile>(stream, p, width);
        return true;
      })) {
    return cudaGetLastError();
  }
  // A table can name a tile measured with aligned rows. Use the largest
  // panel when a run starts at an unaligned address.
  if (!tiled && supports_swiglu_rows(SwiGLUTiles{}, route)) {
    route = 4;
  }
  FusedNetwork panel = p;
  if (!p.d_x) {
    // The panel keeps both projections on chip. Its run can be larger
    // than the tiled run sharing the output-only workspace.
    panel.saved = nullptr;
  }
  launch_swiglu_panels(stream, panel, width, route);
  return cudaGetLastError();
}

/// Column tiles of a GEMM with ``width`` outputs under its routed tile.
long column_tiles(long nodes, int width) {
  long tiles = 0;
  dispatch_tile(nodes, width, [&](auto tile) {
    tiles = ceil_div(width, decltype(tile)::cols);
  });
  return tiles;
}

/// Launch one forward layer. Returns whether the energy still needs
/// head_finalize_kernel, which is the case when the last layer is wider than
/// a tile.
bool launch_layer_forward(cudaStream_t stream,
                          const LayerForward& p,
                          long act) {
  bool finalize = false;
  dispatch_tile(p.nodes, p.dout, [&](auto tile) {
    using Tile = decltype(tile);
    const unsigned grid = Tile::blocks(p.nodes, p.dout);
    const bool vector = aligned_rows(p.x, p.x_stride);
    dispatch_fitting_activation(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      if (vector) {
        layer_forward_kernel<Tile, kAct, true>
            <<<grid, Tile::threads, 0, stream>>>(p);
      } else {
        layer_forward_kernel<Tile, kAct, false>
            <<<grid, Tile::threads, 0, stream>>>(p);
      }
    });
    finalize = p.y == nullptr && p.dout > Tile::cols;
  });
  return finalize;
}

void launch_layer_backward(cudaStream_t stream,
                           const LayerBackward& p,
                           Cotangent source,
                           long act) {
  // An input of zero width has no cotangent to compute.
  if (p.din == 0) {
    return;
  }
  dispatch_tile(p.nodes, p.din, [&](auto tile) {
    using Tile = decltype(tile);
    const unsigned grid = Tile::blocks(p.nodes, p.din);
    dispatch_fitting_activation(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      switch (source) {
        case Cotangent::kHead:
          layer_backward_kernel<Tile, kAct, Cotangent::kHead>
              <<<grid, Tile::threads, 0, stream>>>(p);
          break;
        case Cotangent::kChain:
          layer_backward_kernel<Tile, kAct, Cotangent::kChain>
              <<<grid, Tile::threads, 0, stream>>>(p);
          break;
        case Cotangent::kFormed:
          layer_backward_kernel<Tile, kAct, Cotangent::kFormed>
              <<<grid, Tile::threads, 0, stream>>>(p);
          break;
      }
    });
  });
}

bool aligned_parameter(const torch::Tensor& t) {
  return t.numel() == 0 ||
         reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0;
}

// Validation and binding precede the first run. The independent backward
// has the same layer parameters but does not receive either energy bias.
FittingParameters bind_parameters(const FittingLayerPlan& plan,
                                  const std::vector<torch::Tensor>& ws,
                                  const std::vector<torch::Tensor>& bs,
                                  const std::vector<int64_t>& resnets,
                                  const torch::Tensor& w_head,
                                  int64_t act) {
  const c10::Device device(torch::kCUDA, c10::cuda::current_device());
  check_fitting_parameters(plan, ws, bs, resnets, w_head, device);
  FittingParameters params{plan, act, nullptr};
  const auto bind = [&](const torch::Tensor& t) {
    if (aligned_parameter(t)) {
      return t.const_data_ptr<float>();
    }
    params.aligned_copies.push_back(t.clone());
    return params.aligned_copies.back().const_data_ptr<float>();
  };
  params.w_head = bind(w_head);
  params.layers.reserve(ws.size());
  for (size_t l = 0; l < ws.size(); ++l) {
    const int din = ws[l].size(0);
    const int dout = ws[l].size(1);
    TORCH_CHECK(dout % 4 == 0, "CUDA fitting layer ", l,
                " requires a multiple of four columns");
    params.layers.push_back({bind(ws[l]), bs[l].numel() ? bind(bs[l]) : nullptr,
                             din, dout, resnets[l] && din == dout});
  }
  return params;
}

FittingParameters bind_parameters(const FittingNetwork& fitting) {
  auto params = bind_parameters(fitting.plan, fitting.ws, fitting.bs,
                                fitting.resnets, fitting.w_head, fitting.act);
  check_fitting_biases(fitting.b_head, fitting.bias_atom_e,
                       fitting.w_head.device());
  if (fitting.b_head.numel()) {
    params.b_head = fitting.b_head.const_data_ptr<float>();
  }
  params.bias_atom_e = {fitting.bias_atom_e.const_data_ptr<double>(),
                        fitting.bias_atom_e.numel()};
  return params;
}

// An intermediate activation and its cotangent share the same slot.
// The final projection only writes partial head sums across column tiles.
// A short tail may use a narrower tile than the full run.
FittingScratch layer_scratch(const FittingParameters& params,
                             long nodes,
                             long tail,
                             const torch::TensorOptions& options,
                             bool forward = true) {
  long sizes[2] = {};
  if (nodes) {
    const int last = params.plan.n_layer - 1;
    for (int l = 0; l < last; ++l) {
      auto& size = sizes[l & 1];
      size = std::max(size, nodes * params.layers[l].dout);
    }
    if (forward) {
      const int width = params.layers.back().dout;
      for (long count : {nodes, tail}) {
        if (count && column_tiles(count, width) > 1) {
          auto& size = sizes[last & 1];
          size = std::max(size, count * ceil_div(width, kHeadGroup));
        }
      }
    }
  }
  // Intermediate sheets are vectorized. Partial sums need only scalar
  // alignment but may precede a vectorized second slot.
  return FittingScratch((sizes[0] + 3) / 4 * 4, sizes[1], options);
}

// Each run writes contiguous hidden sheets. The final layer uses its
// activation slot for head partials. A null saved pointer skips all stores
// of pre-activations when no pullback follows.
void fitting_forward_range(cudaStream_t stream,
                           const FittingParameters& params,
                           const float* x,
                           long input_stride,
                           const long* atype,
                           long run_nodes,
                           float* saved,
                           float* const activation[2],
                           double* e) {
  const auto& plan = params.plan;
  LayerForward p{};
  p.w_head = params.w_head;
  p.b_head = params.b_head;
  p.bias_atom_e = params.bias_atom_e;
  p.atype = atype;
  p.e = e;
  p.nodes = run_nodes;
  p.x = x;
  bool finalize = false;
  for (int l = 0; l < plan.n_layer; ++l) {
    const auto& layer = params.layers[l];
    const bool last = l == plan.n_layer - 1;
    p.w = layer.weight;
    p.b = layer.bias;
    p.pre = saved ? saved + plan.offset[l] * run_nodes : nullptr;
    p.y = last ? nullptr : activation[l & 1];
    p.head_partial = last ? activation[l & 1] : nullptr;
    p.din = layer.din;
    p.x_stride = l == 0 ? input_stride : layer.din;
    p.dout = layer.dout;
    p.residual = layer.residual;
    finalize = launch_layer_forward(stream, p, params.act);
    FITTING_CHECK_LAUNCH("graph_fitting layer");
    p.x = p.y;
  }
  if (finalize) {
    head_finalize_kernel<<<ceil_div(run_nodes, 256), 256, 0, stream>>>(
        run_nodes, (int)ceil_div(p.dout, kHeadGroup), p.head_partial, p.b_head,
        p.bias_atom_e, atype, e);
    FITTING_CHECK_LAUNCH("graph_fitting head");
  }
}

// Each layer writes its input cotangent to the other slot, or to d_x at
// the first layer. A non-residual layer with several column tiles consumes
// dpre formed by the layer above, avoiding its recomputation in each tile.
void fitting_backward_range(cudaStream_t stream,
                            const FittingParameters& params,
                            const double* d_e,
                            const float* saved,
                            long run_nodes,
                            float* const slot[2],
                            float* d_x,
                            long input_stride) {
  const auto& plan = params.plan;
  LayerBackward p{};
  p.d_e = d_e;
  p.w_head = params.w_head;
  p.nodes = run_nodes;
  Cotangent source = Cotangent::kHead;
  for (int l = plan.n_layer - 1; l >= 0; --l) {
    const auto& layer = params.layers[l];
    const bool emit = l > 0 && !params.layers[l - 1].residual &&
                      column_tiles(run_nodes, params.layers[l - 1].din) > 1;
    p.pre = saved + plan.offset[l] * run_nodes;
    p.b = layer.bias;
    p.w = layer.weight;
    p.out = l > 0 ? slot[(l - 1) & 1] : d_x;
    p.below_pre = emit ? saved + plan.offset[l - 1] * run_nodes : nullptr;
    p.below_b = emit ? params.layers[l - 1].bias : nullptr;
    p.din = layer.din;
    p.out_stride = l == 0 ? input_stride : layer.din;
    p.dout = layer.dout;
    p.residual = layer.residual;
    launch_layer_backward(stream, p, source, params.act);
    FITTING_CHECK_LAUNCH("graph_fitting backward layer");
    p.dh = p.out;
    source = emit ? Cotangent::kFormed : Cotangent::kChain;
  }
}

/// Launch configuration of ``panels`` panels under shape S: one CTA per
/// panel, in clusters of S::cluster consecutive CTAs. ``cluster`` holds the
/// cluster attribute that the configuration points to.
template <class S>
cudaLaunchConfig_t fused_launch_config(long panels,
                                       cudaStream_t stream,
                                       cudaLaunchAttribute* cluster) {
  cluster->id = cudaLaunchAttributeClusterDimension;
  cluster->val.clusterDim.x = S::cluster;
  cluster->val.clusterDim.y = 1;
  cluster->val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3((unsigned)(panels * S::cluster));
  config.blockDim = dim3(S::threads);
  config.dynamicSmemBytes = S::bytes;
  config.stream = stream;
  config.attrs = cluster;
  config.numAttrs = S::cluster > 1 ? 1 : 0;
  return config;
}

/// Opt the kernel of shape S into its dynamic shared memory and, for a
/// cluster above the portable size of eight, into non-portable cluster sizes,
/// up to the largest cluster that the device launches.
template <class S>
cudaError_t set_fused_attributes(void (*kernel)(FusedNetwork)) {
  if constexpr (S::cluster > 8) {
    const cudaError_t error = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (error != cudaSuccess) {
      return error;
    }
  }
  return cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)S::bytes);
}

struct FusedVariant {
  int64_t activation;
  bool gradient;
};

struct FusedCapacity {
  int version = 0;
  // Single CTAs per SM or clusters per device. A clustered launch requires
  // every panel to be resident at once.
  int resident = 0;

  template <class S>
  bool runs(long nodes) const {
    return resident > 0 &&
           (S::cluster == 1 || resident >= ceil_div(nodes, S::rows));
  }
};

// The activation and derivative select distinct CUDA functions. Bind their
// attributes and occupancy once on the device that will launch the run.
template <class S>
FusedCapacity query_capacity(void (*kernel)(FusedNetwork), int device) {
  using deepmd::cuda_query_supported;
  cudaFuncAttributes attributes{};
  if (S::bytes > deepmd::current_device_caps().max_smem_optin ||
      !cuda_query_supported(cudaFuncGetAttributes(&attributes, kernel)) ||
      attributes.ptxVersion < (S::cluster == 1 ? 70 : 90) ||
      !cuda_query_supported(set_fused_attributes<S>(kernel))) {
    return {};
  }
  int resident = 0;
  if constexpr (S::cluster == 1) {
    if (!cuda_query_supported(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, kernel, S::threads, S::bytes))) {
      return {};
    }
  } else {
    cudaLaunchAttribute cluster;
    const auto config = fused_launch_config<S>(1, nullptr, &cluster);
    int supported = 0, largest = 0;
    if (!cuda_query_supported(cudaDeviceGetAttribute(
            &supported, cudaDevAttrClusterLaunch, device)) ||
        !supported ||
        !cuda_query_supported(
            cudaOccupancyMaxPotentialClusterSize(&largest, kernel, &config)) ||
        largest < S::cluster ||
        !cuda_query_supported(
            cudaOccupancyMaxActiveClusters(&resident, kernel, &config))) {
      return {};
    }
  }
  return {attributes.ptxVersion, resident};
}

template <class S>
FusedCapacity fused_capacity(FusedVariant variant) {
  using Key = std::tuple<c10::DeviceIndex, int64_t, bool>;
  static std::mutex mutex;
  static std::map<Key, FusedCapacity> capacities;
  const auto device = c10::cuda::current_device();
  const Key key{device, variant.activation, variant.gradient};
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = capacities.find(key);
  if (known != capacities.end()) {
    return known->second;
  }
  FusedCapacity capacity;
  dispatch_fitting_activation(variant.activation, [&](auto tag) {
    constexpr int act = decltype(tag)::value;
    const auto kernel = variant.gradient ? fused_network_kernel<S, act, true>
                                         : fused_network_kernel<S, act, false>;
    capacity = query_capacity<S>(kernel, device);
  });
  capacities.emplace(key, capacity);
  return capacity;
}

/// The fused shapes compiled for a hidden width, in the order of the dispatch:
/// the latency shapes, the largest cluster first, then the throughput shapes.
template <int W>
struct FusedShapes;
template <>
struct FusedShapes<64> {
  using Latency = ShapeList<FusedShape<64, 2, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<64, 1, 4, 4, 2, 2, 1, 8>>;
  using Throughput = ShapeList<FusedShape<64, 1, 4, 4, 2, 2, 4, 3>,
                               FusedShape<64, 1, 4, 4, 4, 2, 2, 2, 16>>;
};
template <>
struct FusedShapes<96> {
  using Latency = ShapeList<FusedShape<96, 3, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<96, 1, 4, 4, 2, 3, 1, 8>>;
  using WidePanels = FusedShape<96, 1, 4, 4, 4, 3, 2, 2, 16>;
  using NarrowPanels = FusedShape<96, 1, 4, 4, 2, 3, 3, 3>;
  using Throughput = ShapeList<WidePanels, NarrowPanels>;
};
template <>
struct FusedShapes<192> {
  using Latency = ShapeList<FusedShape<192, 6, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<192, 3, 4, 4, 2, 2, 1, 4, 32>,
                            FusedShape<192, 2, 4, 4, 2, 3, 1, 4, 16>,
                            FusedShape<192, 1, 4, 4, 2, 6, 1, 8>>;
  using Throughput = ShapeList<FusedShape<192, 1, 4, 8, 2, 3, 2, 3>>;
};
template <>
struct FusedShapes<256> {
  using Latency = ShapeList<FusedShape<256, 8, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<256, 4, 4, 4, 2, 2, 1, 4, 32>,
                            FusedShape<256, 2, 4, 4, 2, 4, 1, 4, 16>,
                            FusedShape<256, 1, 4, 4, 2, 8, 1, 7, 8, 3>>;
  using Throughput = ShapeList<FusedShape<256, 1, 8, 8, 2, 4, 1, 3>>;
};
template <>
struct FusedShapes<384> {
  using Latency = ShapeList<FusedShape<384, 12, 2, 4, 4, 1, 1, 4, 32>,
                            FusedShape<384, 6, 4, 4, 2, 2, 1, 4, 32>,
                            FusedShape<384, 4, 4, 4, 2, 3, 1, 4, 16>,
                            FusedShape<384, 3, 4, 4, 2, 4, 1, 4, 16>,
                            FusedShape<384, 2, 4, 4, 2, 6, 1, 3, 16>,
                            FusedShape<384, 1, 8, 4, 1, 12, 1, 3, 8>>;
  using Throughput = ShapeList<>;
};

/// Call ``fn`` with the FusedShapes of ``width``; false for a width that no
/// fused shape is compiled for.
template <typename Fn>
bool with_fused_shapes(long width, Fn&& fn) {
  switch (width) {
    case 64:
      return fn(FusedShapes<64>{});
    case 96:
      return fn(FusedShapes<96>{});
    case 192:
      return fn(FusedShapes<192>{});
    case 256:
      return fn(FusedShapes<256>{});
    case 384:
      return fn(FusedShapes<384>{});
    default:
      return false;
  }
}

/// Call ``visit`` with every fused shape compiled for ``width`` until it
/// returns true; returns whether it did.
template <typename Fn>
bool visit_fused_shapes(long width, Fn&& visit) {
  return with_fused_shapes(width, [&](auto shapes) {
    using Shapes = decltype(shapes);
    return visit_shapes(typename Shapes::Latency{}, visit) ||
           visit_shapes(typename Shapes::Throughput{}, visit);
  });
}

/// Call ``visit`` with the fused shapes of ``width`` that a measurement of
/// the fitting routes compares on runs of ``latency`` or of more panels than
/// multiprocessors: the latency shapes on the former, and on the latter the
/// throughput shapes, or the single-CTA latency shapes of a width that has
/// none; until it returns true. Returns whether it did.
template <typename Fn>
bool visit_compared_shapes(long width, bool latency, Fn&& visit) {
  return with_fused_shapes(width, [&](auto shapes) {
    using Shapes = decltype(shapes);
    if (latency) {
      return visit_shapes(typename Shapes::Latency{}, visit);
    }
    if constexpr (std::is_same_v<typename Shapes::Throughput, ShapeList<>>) {
      return visit_shapes(typename Shapes::Latency{}, [&](auto shape) {
        return decltype(shape)::cluster == 1 && visit(shape);
      });
    } else {
      return visit_shapes(typename Shapes::Throughput{}, visit);
    }
  });
}

/// The route rules require the actual number of multiprocessors.
long fitting_sm_count() {
  const auto& raw = deepmd::current_device_caps().raw;
  C10_CUDA_CHECK(raw.sm_count_status);
  return raw.sm_count;
}

constexpr long two_wide_waves(long resident_panels) {
  return 2 * resident_panels * FusedShapes<96>::WidePanels::rows;
}

/// Up to one panel per SM, prefer the largest cluster that can keep all
/// panels resident. Larger runs use throughput shapes. For width 96 the
/// wider panels win once they fill two waves or require fewer waves.
/// At widths divisible by the large tile width, prefer per-layer execution
/// when the FP32 ridge falls below the hidden layer intensity (width / 4).
int64_t default_fused_route(long width,
                            long run_nodes,
                            FusedVariant variant,
                            bool tail = false) {
  const long sms = fitting_sm_count();
  const long panels = ceil_div(run_nodes, 32);
  const bool latency = panels <= sms;
  if (!latency && width % LargeTile::cols == 0 &&
      deepmd::fp32_ridge() < width / 4.0) {
    return kFittingPerLayer;
  }
  int64_t route = kFittingPerLayer;
  const auto take = [&](auto shape) {
    using S = decltype(shape);
    const auto capacity = fused_capacity<S>(variant);
    // Latency shapes rely on asynchronous copies. A short tail of a
    // standalone fused run may occupy fewer SMs but must still be runnable.
    if (!capacity.template runs<S>(run_nodes) ||
        (latency && capacity.version < 80) ||
        (!tail && S::cluster == 1 && 4 * panels < S::serve_quarters * sms)) {
      return false;
    }
    route = S::key;
    return true;
  };
  with_fused_shapes(width, [&](auto shapes) {
    using Shapes = decltype(shapes);
    if (latency) {
      return visit_shapes(typename Shapes::Latency{}, take);
    }
    if constexpr (std::is_same_v<Shapes, FusedShapes<96>>) {
      using WidePanels = typename Shapes::WidePanels;
      using NarrowPanels = typename Shapes::NarrowPanels;
      const long wide_wave = fused_capacity<WidePanels>(variant).resident * sms;
      const long narrow_wave =
          fused_capacity<NarrowPanels>(variant).resident * sms;
      if (wide_wave > 0 &&
          (!narrow_wave || run_nodes >= two_wide_waves(wide_wave) ||
           ceil_div(ceil_div(run_nodes, WidePanels::rows), wide_wave) <
               ceil_div(ceil_div(run_nodes, NarrowPanels::rows),
                        narrow_wave))) {
        return take(WidePanels{});
      }
      return take(NarrowPanels{});
    } else {
      return visit_shapes(typename Shapes::Throughput{}, take);
    }
  });
  return route;
}

// Workspace sizing and execution use the same shape chosen by the plan.
template <typename Fn>
void with_fused_route(long width, long run_nodes, int64_t route, Fn&& launch) {
  const bool launched = visit_fused_shapes(width, [&](auto shape) {
    if (decltype(shape)::key != route) {
      return false;
    }
    launch(shape);
    return true;
  });
  TORCH_CHECK(launched, "No fused fitting kernel supports ", run_nodes,
              " nodes, width ", width, " and route ", route,
              " on this device.");
}

/// CTAs of the per-layer kernels of ``Tile`` that a multiprocessor of the
/// current device keeps resident, estimated from vectorized forward and
/// chained backward kernels for both activations. Each device answers once.
template <class Tile>
int tile_resident() {
  static std::mutex mutex;
  static std::map<c10::DeviceIndex, int> residents;
  const c10::DeviceIndex device = c10::cuda::current_device();
  const std::lock_guard<std::mutex> lock(mutex);
  const auto known = residents.find(device);
  if (known != residents.end()) {
    return known->second;
  }
  int resident = std::numeric_limits<int>::max();
  for (const auto act : {kFittingTanh, kFittingSilu}) {
    dispatch_fitting_activation(act, [&](auto tag) {
      constexpr int kAct = decltype(tag)::value;
      int forward = 0;
      int backward = 0;
      if (!deepmd::cuda_query_supported(
              cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &forward, layer_forward_kernel<Tile, kAct, true>,
                  Tile::threads, 0))) {
        forward = 0;
      }
      if (!deepmd::cuda_query_supported(
              cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &backward,
                  layer_backward_kernel<Tile, kAct, Cotangent::kChain>,
                  Tile::threads, 0))) {
        backward = 0;
      }
      resident = std::min({resident, forward, backward});
    });
  }
  residents.emplace(device, resident);
  return resident;
}

// A fitting-route table records which route serves each run size of one
// network on one device, as measured at freeze time; the fused energy-force
// operator of DPA4C receives it as a literal argument of the frozen program.
// It holds kRouteTableMagic, the fingerprint of the device it was measured on
// (device_fingerprint), the number n of its intervals of run sizes, the
// inclusive upper bounds of the first n - 1 intervals in increasing order, and
// one choice per interval: kFittingPerLayer or the key of a fused shape
// (FusedShape::key) where the measurement departs from the rules, and
// kFittingRules, which leaves the run to them, everywhere else.

/// First word of a fitting-route table, which also names its layout.
constexpr int64_t kRouteTableMagic = 0x52545431;
/// Words of the device fingerprint of a fitting-route table.
constexpr size_t kFingerprintWords = 11;

/// Fingerprints use raw attributes in the order stored by the frozen table.
/// Conservative dispatch estimates cannot identify a device.
std::array<int64_t, kFingerprintWords> device_fingerprint() {
  const auto& raw = deepmd::current_device_caps().raw;
  C10_CUDA_CHECK(raw.status);
  return {10 * raw.cc_major + raw.cc_minor,
          raw.sm_count,
          raw.l2_bytes,
          raw.regs_per_sm,
          raw.smem_per_sm,
          raw.smem_optin,
          raw.max_threads_per_sm,
          raw.max_blocks_per_sm,
          raw.bus_width,
          raw.mem_clock_khz,
          raw.clock_khz};
}

/// The choice that ``table`` makes for a run of ``run_nodes`` nodes:
/// kFittingPerLayer or the key of a fused shape where the measurement departed
/// from the rules, and kFittingRules where it agreed with them or the table is
/// empty, malformed or measured on a device of another fingerprint.
int64_t table_choice(c10::ArrayRef<int64_t> table, long run_nodes) {
  constexpr size_t kHead = 2 + kFingerprintWords;
  if (table.size() <= kHead || table[0] != kRouteTableMagic) {
    return kFittingRules;
  }
  const auto fingerprint = device_fingerprint();
  if (!std::equal(fingerprint.begin(), fingerprint.end(), table.begin() + 1)) {
    return kFittingRules;
  }
  const int64_t intervals = table[kHead - 1];
  if (intervals < 1 ||
      table.size() != kHead + 2 * static_cast<size_t>(intervals) - 1) {
    return kFittingRules;
  }
  const int64_t* bounds = table.data() + kHead;
  const int64_t* choices = bounds + intervals - 1;
  for (int64_t i = 1; i < intervals - 1; ++i) {
    if (bounds[i - 1] >= bounds[i]) {
      return kFittingRules;
    }
  }
  int64_t interval = 0;
  while (interval < intervals - 1 && run_nodes > bounds[interval]) {
    ++interval;
  }
  return choices[interval];
}

/// The layer plan checks connectivity in channels. Equal projection widths
/// therefore imply square hidden matrices, or value/gate pairs for SwiGLU.
bool fused_network_eligible(const FittingLayerPlan& plan,
                            const std::vector<torch::Tensor>& ws) {
  return plan.n_layer <= kFusedLayers && ws.front().size(0) > 0 &&
         std::all_of(ws.begin(), ws.end(), [&](const auto& w) {
           return w.size(1) == plan.width_max;
         });
}

// A zero table entry denotes a rule, even when it resolves to a particular
// panel. The plan keeps the panel key so subsequent runs need no device query.
struct FittingRoute {
  int64_t choice;
  int64_t launch;
};

FittingRoute fitting_route(const FittingLayerPlan& plan,
                           const std::vector<torch::Tensor>& ws,
                           long run_nodes,
                           c10::ArrayRef<int64_t> table,
                           FusedVariant variant,
                           bool aligned_input = true) {
  const int64_t choice = table_choice(table, run_nodes);
  if (plan.gated()) {
    const bool tiled = aligned_input && ws[0].size(0) % 4 == 0;
    if (supports_swiglu_rows(SwiGLUPanels{}, choice)) {
      return {choice, choice};
    }
    if (supports_swiglu_rows(SwiGLUTiles{}, choice)) {
      return tiled ? FittingRoute{choice, choice} : FittingRoute{4, 4};
    }
    return {kFittingRules, swiglu_rule(run_nodes, plan.hidden_width(), tiled)};
  }
  if (choice == kFittingPerLayer || !fused_network_eligible(plan, ws)) {
    return {kFittingPerLayer, kFittingPerLayer};
  }
  if (choice > 0 && visit_fused_shapes(plan.width_max, [&](auto shape) {
        using S = decltype(shape);
        return S::key == choice &&
               fused_capacity<S>(variant).template runs<S>(run_nodes);
      })) {
    return {choice, choice};
  }
  const int64_t key = default_fused_route(plan.width_max, run_nodes, variant);
  return {key == kFittingPerLayer ? kFittingPerLayer : kFittingRules, key};
}

// Build the fixed-size kernel argument only for a route that uses it.
// The layer connection check already accounts for both SwiGLU columns.
FusedNetwork fused_parameters(const FittingParameters& params,
                              const std::vector<torch::Tensor>& ws) {
  TORCH_CHECK(fused_network_eligible(params.plan, ws),
              "Fused fitting requires a positive input width and at most ",
              kFusedLayers, " layers of one hidden width");
  FusedNetwork p{};
  p.n_layer = params.plan.n_layer;
  p.din = params.layers.front().din;
  p.din_stride = p.din;
  p.w_head = params.w_head;
  p.b_head = params.b_head;
  p.bias_atom_e = params.bias_atom_e;
  for (int l = 0; l < p.n_layer; ++l) {
    const auto& layer = params.layers[l];
    p.w[l] = layer.weight;
    p.b[l] = layer.bias;
    p.residual[l] = layer.residual;
    p.pitch[l] = (layer.din + 3) / 4 * 4;
  }
  return p;
}

// Bind one zero-padded (columns, pitch) sheet per layer. A live network
// builds all its transposes in one launch. The returned tensor owns the
// storage borrowed by p for each subsequent run.
torch::Tensor bind_transposes(cudaStream_t stream,
                              FusedNetwork& p,
                              int columns,
                              const torch::TensorOptions& f32,
                              const std::optional<torch::Tensor>& packed) {
  long elements = 0;
  int max_pitch = 0;
  for (int l = 0; l < p.n_layer; ++l) {
    elements += static_cast<long>(columns) * p.pitch[l];
    max_pitch = std::max(max_pitch, p.pitch[l]);
  }
  if (packed) {
    TORCH_CHECK(packed->defined() && packed->numel() > 0,
                "Packed fitting transpose must not be empty");
    TORCH_CHECK(packed->dim() == 1 && packed->numel() == elements &&
                    packed->scalar_type() == torch::kFloat32 &&
                    packed->device() == f32.device() &&
                    packed->is_contiguous() && aligned_parameter(*packed),
                "Expected a flat contiguous 16-byte aligned fp32 fitting ",
                "transpose of ", elements, " entries on ", f32.device());
  }
  auto storage = packed ? *packed : torch::empty({elements}, f32);
  auto* base = storage.data_ptr<float>();
  TransposedSheets sheets{};
  for (int l = 0; l < p.n_layer; ++l) {
    p.wt[l] = base;
    sheets.wt[l] = base;
    base += static_cast<long>(columns) * p.pitch[l];
  }
  if (!packed) {
    const dim3 grid(ceil_div(max_pitch, kTransposeTile),
                    ceil_div(columns, kTransposeTile), p.n_layer);
    const dim3 block(kTransposeTile, deepmd::kTransposeThreadsY);
    transpose_weights_kernel<<<grid, block, 0, stream>>>(p, columns, sheets);
    FITTING_CHECK_LAUNCH("graph_fitting weight transpose");
  }
  return storage;
}

// Explicit tables and whole-model runs select the full and tail routes
// independently at their respective node counts.
FittingChunkPlan fitting_chunk_plan(const FittingNetwork& fitting,
                                    long nodes,
                                    long run,
                                    c10::ArrayRef<int64_t> table,
                                    bool gradients,
                                    bool aligned_input = true) {
  TORCH_CHECK(nodes >= 0 && run > 0,
              "Expected a nonnegative node count and a positive fitting run, ",
              "got ", nodes, " and ", run);
  if (!nodes) {
    return {};
  }
  run = std::min(nodes, run);
  const long tail = nodes % run;
  const auto choose = [&](long count) {
    return fitting_route(fitting.plan, fitting.ws, count, table,
                         {fitting.act, gradients}, aligned_input)
        .launch;
  };
  const auto full_route = choose(run);
  return {nodes, run, tail, full_route, tail ? choose(tail) : full_route};
}

// A fused backward consumes the last projection in registers. Only
// clustered kernels need an additional sheet for communication. Tiled
// SwiGLU projections use both sheets even without a pullback.
long fitting_workspace(const FittingLayerPlan& plan,
                       const FittingChunkPlan& chunk,
                       bool gradients) {
  const auto size = [&](long nodes, int64_t route) -> long {
    if (!nodes || route == kFittingPerLayer) {
      return gradients ? nodes * plan.saved_width() : 0;
    }
    if (plan.gated()) {
      return supports_swiglu_rows(SwiGLUTiles{}, route)
                 ? nodes * plan.saved_width()
             : gradients ? nodes * plan.width_max
                         : 0;
    }
    const int saved = gradients ? plan.n_layer - 1 : 0;
    bool exchange = false;
    if (gradients || plan.n_layer > 1) {
      with_fused_route(plan.width_max, nodes, route, [&](auto shape) {
        exchange = decltype(shape)::cluster > 1;
      });
    }
    return nodes * plan.width_max * (saved + exchange);
  };
  return std::max(size(chunk.run, chunk.full_route),
                  size(chunk.tail, chunk.tail_route));
}

}  // namespace
