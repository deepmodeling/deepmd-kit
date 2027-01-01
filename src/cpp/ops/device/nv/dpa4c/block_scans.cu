// SPDX-License-Identifier: LGPL-3.0-or-later

#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <utility>

#include "block_launch.h"
#include "block_scans.h"

namespace deepmd_dpa4c {

namespace {

SpinLayout spin_layout_of(std::uint8_t spin_mode) {
  TORCH_CHECK(spin_mode <= 2, "dpa4c_graph_compress: unsupported spin_mode ",
              static_cast<int>(spin_mode));
  return spin_mode == 0 ? SpinLayout::None : SpinLayout::Inline;
}

template <int Channels, int Lmax, SpinLayout Layout>
void launch_for_layout(bool backward,
                       const Arguments& arguments,
                       cudaStream_t stream) {
  if (backward) {
    launch_backward<Channels, Lmax, Layout>(arguments, stream);
  } else {
    launch_forward<Channels, Lmax, Layout>(arguments, stream);
  }
}

/// One stage of the first block of a descriptor of several blocks.
void dispatch_first_stage(int channels,
                          FirstStage stage,
                          const Arguments& arguments,
                          cudaStream_t stream) {
  const SpinLayout layout = spin_layout_of(arguments.spin_mode);
#define DPA4C_BISPECTRUM_FIRST(C, L, LAYOUT)                      \
  if (channels == C && arguments.lmax == L && layout == LAYOUT) { \
    launch_first_stage<C, L, LAYOUT>(stage, arguments, stream);   \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                               \
    return;                                                       \
  }
#include "compiled_shapes.inc"
  TORCH_CHECK(false,
              "dpa4c_graph_compress: uncompiled CUDA first-block shape "
              "(channels=",
              channels, ", lmax=", arguments.lmax,
              ", spin_mode=", static_cast<int>(arguments.spin_mode),
              "); rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for "
              "non-preset custom shapes");
}

/// One stage of a further message-passing block.
void dispatch_block(int channels,
                    BlockStage stage,
                    const BlockArguments& arguments,
                    cudaStream_t stream) {
#define DPA4C_BISPECTRUM_BLOCK(C, L)                \
  if (channels == C && arguments.edges.lmax == L) { \
    launch_block<C, L>(stage, arguments, stream);   \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                 \
    return;                                         \
  }
#include "compiled_shapes.inc"
  TORCH_CHECK(false,
              "dpa4c_graph_compress: uncompiled CUDA further-block shape "
              "(channels=",
              channels, ", lmax=", arguments.edges.lmax,
              "); rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for "
              "non-preset custom shapes");
}

/// Call ``body`` with a value of the integer type that source indices of
/// ``kind`` take in the kernels: ``long`` for 64-bit indices and
/// ``std::uint32_t`` for 32-bit ones.
template <class Body>
void with_index_type(IndexKind kind, const Body& body) {
  if (kind == IndexKind::Bits64) {
    body(long{});
  } else {
    body(std::uint32_t{});
  }
}

// === Edges of a further block ===
//
// A further block reads the edges of the graph inside its own cutoff, which
// may lie below that of the graph: every message of an edge beyond it carries
// the envelope of the block, which vanishes there with its slope. A block of
// a smaller cutoff therefore scans a graph of its own, which holds the edges
// of every row inside the cutoff in the order of the row, so that its scans
// visit no edge whose messages vanish.

constexpr int kSelectThreads = 256;
constexpr int kSelectWarps = kSelectThreads / deepmd_dpa4c::kWarpSize;

/// Whether an edge lies inside the cutoff whose square, widened by a relative
/// 1e-5, is ``bound``. The regularized length of edge_geometry is at least
/// the length of the vector, so every edge that the envelope of the cutoff
/// reads inside it is kept, and the edges kept beyond it carry an envelope of
/// zero.
__device__ __forceinline__ bool inside_cutoff(const float* edge_vec,
                                              long position,
                                              float bound) {
  const float x = edge_vec[position * 3 + 0];
  const float y = edge_vec[position * 3 + 1];
  const float z = edge_vec[position * 3 + 2];
  return x * x + y * y + z * z < bound;
}

/// The number of edges of every row inside the cutoff, into
/// ``counts[row + 1]``. One warp counts one row.
__global__ void __launch_bounds__(kSelectThreads)
    count_block_edges_kernel(const long* row_ptr,
                             const float* edge_vec,
                             long rows,
                             float bound,
                             long* counts) {
  const long row =
      static_cast<long>(blockIdx.x) * kSelectWarps + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  long count = 0;
  for (long position = row_ptr[row] + lane; position < row_ptr[row + 1];
       position += 32) {
    count += inside_cutoff(edge_vec, position, bound) ? 1 : 0;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    count += __shfl_xor_sync(0xffffffffu, count, offset);
  }
  if (lane == 0) {
    counts[row + 1] = count;
  }
}

/// The edges of every row inside the cutoff, in the order of the row, from
/// ``block_row_ptr[row]`` on. One warp moves one row, 32 edges at a time, each
/// kept edge to its rank among the kept edges before it.
template <typename index_t>
__global__ void __launch_bounds__(kSelectThreads)
    gather_block_edges_kernel(const long* row_ptr,
                              const index_t* source,
                              const float* edge_vec,
                              long rows,
                              float bound,
                              const long* block_row_ptr,
                              index_t* block_source,
                              float* block_vec) {
  const long row =
      static_cast<long>(blockIdx.x) * kSelectWarps + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  const unsigned before = (1u << lane) - 1u;
  const long end = row_ptr[row + 1];
  long target = block_row_ptr[row];
  for (long first = row_ptr[row]; first < end; first += 32) {
    const long position = first + lane;
    const bool keep =
        position < end && inside_cutoff(edge_vec, position, bound);
    const unsigned kept = __ballot_sync(0xffffffffu, keep);
    if (keep) {
      const long slot = target + __popc(kept & before);
      block_source[slot] = source[position];
      block_vec[slot * 3 + 0] = edge_vec[position * 3 + 0];
      block_vec[slot * 3 + 1] = edge_vec[position * 3 + 1];
      block_vec[slot * 3 + 2] = edge_vec[position * 3 + 2];
    }
    target += __popc(kept);
  }
}

/// Keep qualifying edges in row order in a separate allocation sized to
/// the input capacity. The new row pointers delimit the populated prefix.
EdgeGraph select_block_edges(const EdgeGraph& graph,
                             double cutoff,
                             cudaStream_t stream) {
  const long rows = graph.row_ptr.numel() - 1;
  const float bound = static_cast<float>(cutoff * cutoff * (1.0 + 1e-5));
  auto counts = torch::zeros({rows + 1}, graph.row_ptr.options());
  EdgeGraph selected{graph.index_kind, torch::Tensor(),
                     torch::empty_like(graph.source),
                     torch::empty_like(graph.edge_vec)};
  if (rows == 0) {
    selected.row_ptr = counts;
    return selected;
  }
  const int blocks = static_cast<int>((rows + kSelectWarps - 1) / kSelectWarps);
  count_block_edges_kernel<<<blocks, kSelectThreads, 0, stream>>>(
      graph.row_ptr.data_ptr<long>(), graph.edge_vec.data_ptr<float>(), rows,
      bound, counts.data_ptr<long>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  selected.row_ptr = counts.cumsum(0);
  with_index_type(graph.index_kind, [&](auto index) {
    using index_t = decltype(index);
    gather_block_edges_kernel<index_t><<<blocks, kSelectThreads, 0, stream>>>(
        graph.row_ptr.data_ptr<long>(),
        static_cast<const index_t*>(graph.source.data_ptr()),
        graph.edge_vec.data_ptr<float>(), rows, bound,
        selected.row_ptr.data_ptr<long>(),
        static_cast<index_t*>(selected.source.data_ptr()),
        selected.edge_vec.data_ptr<float>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return selected;
}

// === Rows that read halo rows ===
//
// On a node set whose halo rows arrive from other processes, an edge scan
// first visits the rows whose entries are all owned rows, which read nothing
// of the halo, while the halo rows are exchanged, and the other rows once the
// exchange completes. A canonical graph holds both directions of every bond,
// so the same rows serve the forward, which reads the source features of the
// entries, and the backward, which reads their destination cotangents.

/// The rows of a run of ``count`` rows of a graph, ascending: those whose
/// entries are all owned (inner), then the others (border), each list in a
/// row of ``rows`` (2, count), and their numbers in ``counts`` (2), both on
/// the device.
struct DynamicRows {
  torch::Tensor rows;
  torch::Tensor counts;
};

/// Whether every row of the run reads only owned rows, into ``inner``: one
/// warp checks the entries of one row.
template <typename index_t>
__global__ void __launch_bounds__(kSelectThreads)
    inner_rows_kernel(const long* row_ptr,
                      const index_t* source,
                      long rows,
                      long owned,
                      int* inner) {
  const long row =
      static_cast<long>(blockIdx.x) * kSelectWarps + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const int lane = threadIdx.x % 32;
  bool reads_halo = false;
  for (long position = row_ptr[row] + lane; position < row_ptr[row + 1];
       position += 32) {
    reads_halo |= static_cast<long>(source[position]) >= owned;
  }
  const bool any = __any_sync(0xffffffffu, reads_halo);
  if (lane == 0) {
    inner[row] = any ? 0 : 1;
  }
}

/// Every row of the run into its list, at the rank the inclusive counts
/// ``inner_rank`` give it, and the numbers of both lists.
__global__ void split_rows_kernel(const int* inner,
                                  const int* inner_rank,
                                  long rows,
                                  int* lists,
                                  int* counts) {
  const long row = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const int before = inner_rank[row] - inner[row];
  if (inner[row] != 0) {
    lists[before] = static_cast<int>(row);
  } else {
    lists[rows + row - before] = static_cast<int>(row);
  }
  if (row == rows - 1) {
    counts[0] = inner_rank[row];
    counts[1] = static_cast<int>(rows) - inner_rank[row];
  }
}

/// Split the first run at the current cutoff on an unprepared graph.
DynamicRows split_rows(const EdgeGraph& graph,
                       long count,
                       long owned,
                       cudaStream_t stream) {
  const auto i32 = graph.row_ptr.options().dtype(torch::kInt32);
  auto inner = torch::empty({count}, i32);
  DynamicRows split{torch::empty({2, count}, i32), torch::empty({2}, i32)};
  const int blocks =
      static_cast<int>((count + kSelectWarps - 1) / kSelectWarps);
  const long* row_ptr = graph.row_ptr.data_ptr<long>();
  with_index_type(graph.index_kind, [&](auto index) {
    using index_t = decltype(index);
    inner_rows_kernel<index_t><<<blocks, kSelectThreads, 0, stream>>>(
        row_ptr, static_cast<const index_t*>(graph.source.data_ptr()), count,
        owned, inner.data_ptr<int>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const auto rank = inner.cumsum(0, torch::kInt32);
  split_rows_kernel<<<static_cast<int>((count + 255) / 256), 256, 0, stream>>>(
      inner.data_ptr<int>(), rank.data_ptr<int>(), count,
      split.rows.data_ptr<int>(), split.counts.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return split;
}

/// A tiled scan overlaps only its first run with communication. In each
/// sorted list the rows of that run form a prefix. Its two lengths follow
/// from one lower bound on the inner rows without a device-to-host read.
__global__ void first_run_counts(const int* rows,
                                 int inner,
                                 int run,
                                 int* counts) {
  int first = 0;
  int last = min(inner, run);
  while (first < last) {
    const int mid = first + (last - first) / 2;
    if (rows[mid] < run) {
      first = mid + 1;
    } else {
      last = mid;
    }
  }
  counts[0] = first;
  counts[1] = run - first;
}

/// Both block layouts scan the same receiver lists. A certified candidate
/// mask covers every cutoff in the stack and every step of the plan. Other
/// callers derive the lists from the instantaneous edges of each cutoff.
class BlockScans {
 public:
  explicit BlockScans(const BlockPass& pass) : halo_(pass.halo) {
    const long blocks = pass.further.records.size(0);
    graphs_.reserve(blocks);
    for (long b = 0; b < blocks; ++b) {
      const double previous = b == 0 ? pass.rcut : pass.further.cutoffs[b - 1];
      const EdgeGraph& before = b == 0 ? pass.graph : graphs_.back();
      graphs_.push_back(pass.further.cutoffs[b] < previous
                            ? select_block_edges(before,
                                                 pass.further.cutoffs[b],
                                                 pass.head.run.stream)
                            : before);
    }
    if (!halo_.owned || !halo_.can_overlap()) {
      return;
    }
    const long count = std::min(pass.run, halo_.owned);
    split_ = halo_.row_split();
    if (split_.known) {
      if (split_.rows && count < halo_.owned) {
        counts_ = torch::empty(
            {2}, pass.graph.row_ptr.options().dtype(torch::kInt32));
        first_run_counts<<<1, 1, 0, pass.head.run.stream>>>(
            split_.rows, split_.inner, static_cast<int>(count),
            counts_.data_ptr<int>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        split_.counts = counts_.data_ptr<int>();
      }
      return;
    }
    dynamic_.reserve(blocks);
    for (long b = 0; b < blocks; ++b) {
      dynamic_.push_back(
          b > 0 && graphs_[b].row_ptr.is_same(graphs_[b - 1].row_ptr)
              ? dynamic_.back()
              : split_rows(graphs_[b], count, halo_.owned,
                           pass.head.run.stream));
    }
  }

  Arguments edges(long b, Arguments args) const {
    const EdgeGraph& graph = graphs_[b];
    args.destination_row_ptr = graph.row_ptr.data_ptr<long>() + args.node_begin;
    args.edge_index = graph.source.data_ptr();
    args.edge_vec = graph.edge_vec.data_ptr<float>();
    return args;
  }

  // A ghost-only rank may forward rows even though it has no runs.
  void exchange_without_runs(const torch::Tensor& exchanged) const {
    if (!halo_.owned) {
      halo_.exchange(exchanged);
    }
  }

  template <class Launch>
  void run(BlockStage stage,
           const BlockArguments& block,
           long b,
           long begin,
           const torch::Tensor& exchanged,
           const Launch& launch) const {
    if (begin != 0) {
      launch(stage, block);
      return;
    }
    if (!split_.rows && dynamic_.empty()) {
      halo_.exchange(exchanged);
      launch(stage, block);
      return;
    }
    BlockArguments part = block;
    part.scan_rows =
        split_.rows ? split_.rows : dynamic_[b].rows.data_ptr<int>();
    part.scan_row_count =
        split_.counts ? split_.counts : dynamic_[b].counts.data_ptr<int>();
    halo_.exchange(exchanged, [&] { launch(stage, part); });
    if (split_.known && !split_.border) {
      return;
    }
    part.scan_rows += split_.rows ? split_.inner : dynamic_[b].rows.size(1);
    ++part.scan_row_count;
    launch(stage, part);
  }

 private:
  const deepmd::HaloPlan& halo_;
  std::vector<EdgeGraph> graphs_;
  deepmd::RowSplit split_;
  torch::Tensor counts_;
  std::vector<DynamicRows> dynamic_;
};

}  // namespace

void dispatch(int channels,
              bool backward,
              const Arguments& arguments,
              cudaStream_t stream) {
  const SpinLayout layout = spin_layout_of(arguments.spin_mode);
#define DPA4C_BISPECTRUM_FIRST(C, L, LAYOUT)                      \
  if (channels == C && arguments.lmax == L && layout == LAYOUT) { \
    launch_for_layout<C, L, LAYOUT>(backward, arguments, stream); \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                               \
    return;                                                       \
  }
#include "compiled_shapes.inc"
  TORCH_CHECK(false, "dpa4c_graph_compress: uncompiled CUDA shape (channels=",
              channels, ", lmax=", arguments.lmax,
              ", spin_mode=", static_cast<int>(arguments.spin_mode),
              "); rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for "
              "non-preset custom shapes");
}

/// All runs of a block publish their node maps before the next block scans
/// the refreshed halo. The reverse pass exchanges destination cotangents,
/// then pulls each source cotangent through its maps and the previous
/// readout. A deferred head consumes all owned rows between the two passes.
torch::Tensor evaluate_further_blocks(const BlockPass& pass) {
  const GraphRuns& runs = pass.first;
  const Dimensions& widths = pass.head.run.widths;
  const BlockWidths& sizes = pass.further.widths;
  const torch::Tensor& records = pass.further.records;
  const long block_count = records.size(0);
  const long node_count = runs.base.node_count;
  const long owned = pass.halo.owned;
  const long run = pass.run;
  const long state_stride = widths.state_stride;
  const int channels = pass.channels;
  const cudaStream_t stream = pass.head.run.stream;
  const auto f32 = runs.descriptor.options();
  float* const state = runs.state.data_ptr<float>();
  const bool deferred = static_cast<bool>(pass.head.all);
  const bool gradients = pass.head.run.seed != nullptr;

  const BlockScans scans(pass);
  const auto launch = [&](BlockStage stage, const BlockArguments& block) {
    dispatch_block(channels, stage, block, stream);
  };

  // === Node buffers ===
  // The backward revisits every intermediate state and transport. A deferred
  // head also needs the final block's buffers after the global field solve.
  // For energies alone the next node maps consume the run state immediately.
  // Adjacent blocks need distinct source rows until all runs have read them.
  // Only exchanged features and cotangents address neighbors in the halo.
  const long kept = gradients ? block_count - 1 + deferred : 0;
  const long slots = gradients ? block_count : std::min<long>(2, block_count);
  auto first_state = torch::empty({owned, state_stride}, f32);
  auto states = torch::empty({kept, owned, state_stride}, f32);
  auto transports = torch::empty({kept, owned, sizes.transport}, f32);
  auto sources = torch::empty({slots, node_count, sizes.source}, f32);
  auto centers = torch::empty({slots, owned, kBlockHeads}, f32);
  auto divisors = torch::empty({owned, 2}, f32);
  // Adjacent attention blocks alternate read and write buffers. A single
  // attention block consumes its cotangents without a preceding writer.
  torch::Tensor cotangents, center_gradient, carried, onsite;
  if (gradients) {
    cotangents = torch::empty(
        {std::min<long>(block_count, 2), node_count, sizes.cotangent}, f32);
    center_gradient = torch::empty({owned, kBlockHeads}, f32);
    carried = torch::empty({owned, state_stride}, f32);
    if (widths.spin_mode) {
      onsite = torch::empty({run, 3}, f32);
    }
  }
  auto transport = gradients && kept < block_count
                       ? torch::empty({run, sizes.transport}, f32)
                       : torch::Tensor();

  const auto rows = [](const torch::Tensor& buffer, long begin) {
    return buffer.data_ptr<float>() + begin * buffer.size(-1);
  };
  // The launch of further block ``b`` over the run of ``edges``.
  const auto block_arguments = [&](const Arguments& edges, long b) {
    BlockArguments block;
    block.edges = edges;
    block.record = records[b].data_ptr<float>();
    block.descriptor_width = widths.output_width;
    block.descriptor_stride = widths.output_stride;
    block.descriptor_divisor_offset = widths.divisor_offset;
    block.moment_width = widths.moment_width;
    block.state_stride = static_cast<int>(state_stride);
    block.first_state = first_state.data_ptr<float>();
    block.sources = sources[b % slots].data_ptr<float>();
    block.centers = centers[b % slots].data_ptr<float>();
    block.divisors = divisors.data_ptr<float>();
    if (gradients) {
      block.cotangents = cotangents[b % 2].data_ptr<float>();
      block.carried = carried.data_ptr<float>();
      block.center_gradient = rows(center_gradient, edges.node_begin);
    }
    return block;
  };
  // Every readout VJP of a run adds the on-site magnetic gradient of its
  // invariants.
  const auto node_backward = [&](Arguments node, long begin, long count) {
    if (widths.spin_mode) {
      node.spin_gradient = onsite.data_ptr<float>();
    }
    dispatch_first_stage(channels, FirstStage::NodeBackward, node, stream);
    if (widths.spin_mode) {
      runs.spin_gradient.narrow(0, begin, count)
          .add_(onsite.narrow(0, 0, count));
    }
  };

  // The launch of further block ``b`` over the run of ``count`` rows from
  // ``begin``, which writes the moments and the transport of the block to
  // the node rows of the run, or, for the last block of a head that completes
  // each run in turn, to run buffers.
  const auto further_run = [&](long b, long begin, long count) {
    Arguments edges = scans.edges(b, runs.window(begin, count));
    edges.state_out = b < kept ? rows(states[b], begin) : state;
    BlockArguments block = block_arguments(edges, b);
    if (gradients) {
      block.transport =
          b < kept ? rows(transports[b], begin) : transport.data_ptr<float>();
    }
    return std::make_pair(edges, block);
  };
  // The readout VJP of the last block over a run, from the cotangent that the
  // head left in the descriptor rows of the run, and the destination
  // cotangents of the block, which its backward reads.
  const auto finish_last_run = [&](Arguments edges, BlockArguments block,
                                   long begin, long count) {
    edges.descriptor_gradient = edges.descriptor;
    edges.state = edges.state_out;
    edges.moment_gradient = state;
    node_backward(edges, begin, count);
    block.moment_gradient = state;
    block.accumulate_carried = false;
    dispatch_block(channels, BlockStage::Cotangents, block, stream);
  };

  // === Forward: the first block and the node maps of the second ===
  for (long begin = 0; begin < owned; begin += run) {
    const long count = std::min(run, owned - begin);
    Arguments first = runs.window(begin, count);
    first.state_out = rows(first_state, begin);
    dispatch(channels, false, first, stream);
    BlockArguments maps = block_arguments(first, 0);
    dispatch_block(channels, BlockStage::Maps, maps, stream);
  }

  // === Forward: the further blocks ===
  for (long b = 0; b < block_count; ++b) {
    const bool last = b + 1 == block_count;
    scans.exchange_without_runs(sources[b % slots]);
    for (long begin = 0; begin < owned; begin += run) {
      const long count = std::min(run, owned - begin);
      auto [edges, block] = further_run(b, begin, count);
      scans.run(BlockStage::Forward, block, b, begin, sources[b % slots],
                launch);
      edges.divisors = rows(divisors, begin);
      dispatch_first_stage(channels, FirstStage::Readout, edges, stream);
      if (!last) {
        BlockArguments maps = block_arguments(edges, b + 1);
        dispatch_block(channels, BlockStage::Maps, maps, stream);
        continue;
      }
      if (deferred) {
        continue;
      }
      // The cotangent replaces the descriptor, which the run no longer needs.
      pass.head.run(begin, count, edges.descriptor, edges.descriptor);
      if (gradients) {
        finish_last_run(edges, block, begin, count);
      }
    }
    if (last && deferred) {
      pass.head.all();
      if (!gradients) {
        return {};
      }
      for (long begin = 0; begin < owned; begin += run) {
        const long count = std::min(run, owned - begin);
        auto [edges, block] = further_run(b, begin, count);
        edges.divisors = rows(divisors, begin);
        finish_last_run(edges, block, begin, count);
      }
    }
  }

  if (!gradients) {
    return {};
  }
  // === Backward: the further blocks in reverse, then the first block ===
  auto block_virial = torch::zeros({node_count, 9}, f32);
  auto source_gradient = torch::empty({run, sizes.source}, f32);
  auto keys_gradient = torch::empty({run, state_stride}, f32);
  auto map_cotangent = torch::empty({run, sizes.node}, f32);
  for (long b = block_count - 1; b >= 0; --b) {
    const torch::Tensor input = b == 0 ? first_state : states[b - 1];
    scans.exchange_without_runs(cotangents[b % 2]);
    for (long begin = 0; begin < owned; begin += run) {
      const long count = std::min(run, owned - begin);
      Arguments edges = scans.edges(b, runs.window(begin, count));
      edges.force = runs.force;
      edges.state_out = rows(input, begin);
      BlockArguments block = block_arguments(edges, b);
      block.source_gradient = source_gradient.data_ptr<float>();
      block.source_virial = rows(block_virial, begin);
      scans.run(BlockStage::Backward, block, b, begin, cotangents[b % 2],
                launch);

      // The invariants of the block before, which the node maps of the
      // block read, then their cotangent.
      edges.divisors = rows(divisors, begin);
      dispatch_first_stage(channels, FirstStage::Readout, edges, stream);
      block.keys_gradient = keys_gradient.data_ptr<float>();
      block.map_cotangent = map_cotangent.data_ptr<float>();
      dispatch_block(channels, BlockStage::MapBackward, block, stream);
      edges.descriptor_gradient = edges.descriptor;
      edges.state = edges.state_out;
      edges.moment_gradient = state;
      node_backward(edges, begin, count);
      auto gradient = runs.state.narrow(0, 0, count);
      gradient.add_(keys_gradient.narrow(0, 0, count));
      if (b > 0) {
        BlockArguments before = block_arguments(edges, b - 1);
        before.moment_gradient = state;
        before.transport = rows(transports[b - 1], begin);
        before.accumulate_carried = true;
        dispatch_block(channels, BlockStage::Cotangents, before, stream);
        continue;
      }
      gradient.add_(carried.narrow(0, begin, count));
      Arguments first = runs.window(begin, count);
      first.moment_gradient = state;
      runs.attach_force(first);
      dispatch_first_stage(channels, FirstStage::EdgeBackward, first, stream);
    }
  }

  return block_virial;
}

}  // namespace deepmd_dpa4c
