// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <utility>

#include "host/frame.h"
#include "session/archive.h"

namespace deepmd::runtime {

// The program reads the position of each center, and image geometry only
// when a descriptor or a strain derivative needs it in a second precision.
// An owner index exchanges features locally without merging image forces.
struct RankedGraphTensorPack : GraphTensorPack {
  at::Tensor centers, displacements, sources, coord, token_mask, owner_index;
};

struct RankedGraph {
  const ProgramMetadata& program;
  const at::Tensor& exclusions;

  // The int64 program indices own their storage even when the CPU upload
  // borrows a temporary host vector for the extended source rows.
  static std::pair<at::Tensor, at::Tensor> upload(SkinTopology topology,
                                                  const torch::Device& device) {
    const auto [index, images] = uploadSkinTopology(topology, device);
    return {index.to(at::kLong), images.to(at::kLong)};
  }

  // Each physical edge supplies four site pairs in corresponding blocks.
  // The last two blocks connect each center to its own partner.
  static std::pair<at::Tensor, at::Tensor> upload(SkinTopology topology,
                                                  const torch::Device& device,
                                                  std::int64_t owned,
                                                  std::int64_t total) {
    const bool folded = topology.node_count == owned && total > owned;
    const auto [index, images] = upload(std::move(topology), device);
    const auto centers = at::arange(owned, index.options());
    const auto dst = index.select(0, 1);
    const auto destinations =
        at::cat({dst, dst, dst + owned, dst + owned, centers, centers + owned});
    const auto expand = [&](const at::Tensor& src) {
      const auto ghost = src >= owned;
      const auto real = at::where(ghost, src + owned, src);
      const auto partner = at::where(ghost, src + total, src + owned);
      return at::cat({real, partner, real, partner, centers + owned, centers});
    };
    const auto extended = expand(images);
    const auto sources = expand(index.select(0, 0));
    const auto pairs = at::stack({sources, destinations});
    if (folded) {
      return {pairs, extended};
    }
    // Explicit lists retain the extended site order across rebuilds.
    const auto order = at::argsort(extended, /*stable=*/true);
    return {pairs.index_select(1, order), extended.index_select(0, order)};
  }

  RankedGraphTensorPack standalone(StandaloneFrame& frame,
                                   const at::Tensor& positions,
                                   const torch::Device& device) const {
    const auto [index, images] = upload(frame.skin(), device);
    auto graph = assemble(index, images, positions,
                          type_tensor(frame.types, frame.types.size(), device),
                          frame.owned, frame.owned, &frame);
    if (program.reads_owner) {
      graph.owner_index = at::arange(frame.owned, graph.atype.options());
    }
    return graph;
  }

  // Physical positions and moments include images, whereas count covers
  // only the nodes retained for message passing and output reduction.
  RankedGraphTensorPack assemble(const at::Tensor& index,
                                 const at::Tensor& images,
                                 const at::Tensor& positions,
                                 const at::Tensor& types,
                                 std::int64_t count,
                                 std::int64_t owned,
                                 StandaloneFrame* frame = nullptr,
                                 const at::Tensor& spin = {},
                                 const at::Tensor& scale = {}) const {
    const bool paired = program.spin_scheme == SpinScheme::Virtual;
    auto sites = positions;
    auto species = types;
    if (paired) {
      const auto shift = spin * scale.index_select(0, types).unsqueeze(1);
      sites = pack_sites(positions, positions + shift, owned);
      species = pack_sites(types, types + program.ntypes, owned);
      count *= 2;
    }
    RankedGraphTensorPack graph;
    const auto local = paired ? 2 * owned : owned;
    graph.atype = species.narrow(0, 0, count);
    graph.n_node = at::full({1}, count, types.options());
    graph.n_local =
        local == count ? graph.n_node : at::full({1}, local, types.options());
    const auto coord_dtype = program.coord_dtype();
    const auto edge_dtype = program.edge_fp32 ? at::kFloat : at::kDouble;
    if (program.molecular) {
      graph.coord = positions.narrow(0, 0, count).to(coord_dtype);
      // Host frames contain only real atoms between the two special tokens.
      graph.token_mask =
          at::ones({1, count + 2}, types.options().dtype(at::kBool));
    }
    if (program.selection_limit < 0) {
      graph.edge_index = at::empty({2, 0}, types.options());
      graph.edge_vec = at::empty({0, 3}, positions.options().dtype(edge_dtype));
      graph.edge_mask = at::empty({0}, types.options().dtype(at::kBool));
      return graph;
    }

    // Rank in the search precision. Round each endpoint to model precision
    // before subtraction, retaining the unrounded image for mixed consumers.
    const auto ids =
        select(index, images, sites, graph.atype, local, paired, frame);
    graph.edge_index = index.index_select(1, ids);
    const auto src = images.index_select(0, ids);
    const auto dst = graph.edge_index.select(0, 1);
    graph.edge_mask = at::ones_like(ids, ids.options().dtype(at::kBool));
    if (paired) {
      // Virtual sites retain their slots. The descriptor determines
      // whether shorter prefixes include these masked positions.
      graph.edge_mask =
          applyPairExclusion(graph.edge_index, graph.edge_mask, graph.atype,
                             exclusions, 2 * program.ntypes);
    }
    graph.centers = sites.narrow(0, 0, count).to(coord_dtype);
    const auto source = sites.index_select(0, src).to(coord_dtype);
    const auto center = graph.centers.index_select(0, dst);
    graph.edge_vec = source.to(edge_dtype) - center.to(edge_dtype);
    if (program.reads_sources) {
      graph.sources = source;
    }
    if (program.reads_displacements) {
      if (paired) {
        // Fixed-spin strain moves only the physical origins. Intra-atom
        // partner edges have exactly zero strain displacement.
        const auto origins =
            pack_sites(positions, positions, owned).to(coord_dtype);
        graph.displacements =
            origins.index_select(0, src) - origins.index_select(0, dst);
      } else {
        graph.displacements =
            edge_dtype == coord_dtype ? graph.edge_vec : source - center;
      }
    }
    return graph;
  }

 private:
  static at::Tensor pack_sites(const at::Tensor& real,
                               const at::Tensor& partner,
                               std::int64_t owned) {
    return at::cat({real.slice(0, 0, owned), partner.slice(0, 0, owned),
                    real.slice(0, owned), partner.slice(0, owned)});
  }

  // Both centers admit both sites of every selected physical image.
  // The union contains each center's entire first selection, so the number
  // of survivors in each distance group cannot change. Within a tie the
  // local sites stay first, followed by real and then virtual ghosts.
  static at::Tensor reselect_sites(const at::Tensor& order,
                                   const at::Tensor& keep,
                                   const at::Tensor& sorted,
                                   const at::Tensor& distance,
                                   const at::Tensor& images,
                                   std::int64_t local,
                                   std::int64_t total) {
    const auto edges = (images.numel() - local) / 4;
    const auto selected = at::empty_like(keep).scatter_(0, order, keep);
    const auto admitted =
        selected.narrow(0, 0, 4 * edges).view({4, edges}).any(0);
    const auto eligible = at::cat({admitted, admitted, admitted, admitted,
                                   at::ones({local}, keep.options())});
    const auto distances = distance.index_select(0, order);
    const auto boundary = (sorted.slice(0, 1) != sorted.slice(0, 0, -1)) |
                          (distances.slice(0, 1) != distances.slice(0, 0, -1));
    const auto group =
        at::cat({at::zeros({1}, keep.options()), boundary}).cumsum(0);
    // Extended site blocks are local real, local virtual, ghost real,
    // ghost virtual. Only the last block changes priority across shifts.
    const auto priority = (images >= (total + local) / 2).to(at::kLong);
    priority.masked_fill_(~eligible, 2);
    const auto key = 3 * group + priority.index_select(0, order);
    return order.index_select(0, at::argsort(key, /*stable=*/true));
  }

  at::Tensor select(const at::Tensor& index,
                    const at::Tensor& images,
                    const at::Tensor& sites,
                    const at::Tensor& types,
                    std::int64_t local,
                    bool paired,
                    StandaloneFrame* frame) const {
    if (program.selection_limit == 0 || images.numel() == 0) {
      return at::empty({0}, images.options());
    }
    const auto dst = index.select(0, 1);
    const auto delta =
        sites.index_select(0, images) - sites.index_select(0, dst);
    const auto distance = at::linalg_vector_norm(delta, 2, {-1});
    const auto inside = distance <= program.rcut;
    const auto valid = paired ? inside
                              : applyPairExclusion(index, inside, types,
                                                   exclusions, program.ntypes);
    // Excluded physical pairs consume no slots in either neighbor list.
    // Virtual sites retain their ranks and receive a mask after selection.
    distance.masked_fill_(~valid, std::numeric_limits<double>::infinity());
    at::Tensor by_distance;
    if (frame) {
      // A cell search visits spatial bins. Restore the image order used
      // for distance ties: translation, site block, then physical owner.
      auto priority = index.select(0, 0);
      if (!frame->shift_rank.empty()) {
        auto& ranks = frame->shift_rank;
        const auto size = static_cast<std::int64_t>(ranks.size());
        auto shifts = torch::from_blob(ranks.data(), {size}, at::kLong)
                          .to(index.device());
        if (paired) {
          shifts = pack_sites(shifts, shifts, local / 2);
        }
        priority = shifts.index_select(0, images) * local + priority;
      }
      const auto first = at::argsort(priority, /*stable=*/true);
      by_distance = first.index_select(
          0, at::argsort(distance.index_select(0, first), /*stable=*/true));
    } else {
      by_distance = at::argsort(distance, /*stable=*/true);
    }
    const auto destinations = dst.index_select(0, by_distance);
    const auto by_center = at::argsort(destinations, /*stable=*/true);
    auto order = by_distance.index_select(0, by_center);
    const auto sorted = destinations.index_select(0, by_center);
    const auto starts =
        at::searchsorted(sorted, at::arange(local, sorted.options()));
    const auto rank = at::arange(order.size(0), order.options()) -
                      starts.index_select(0, sorted);
    const auto keep =
        (rank < program.selection_limit) & valid.index_select(0, order);
    if (paired && frame && !frame->shift_rank.empty()) {
      order = reselect_sites(order, keep, sorted, distance, images, local,
                             sites.size(0));
    }
    return order.index_select(0, at::nonzero(keep).flatten());
  }
};

}  // namespace deepmd::runtime
