// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <utility>

#include "graph_assembly.h"

namespace deepmd::ptexpt {

// A graph edge addresses the source node for messages and the extended
// image for geometry. Keep image positions and strain displacements only
// when requested, in the same precision as the centers.
struct RankedGraphTensorPack : GraphTensorPack {
  at::Tensor centers, displacements, sources;
};

struct RankedGraph {
  at::Tensor exclusions;
  int ntypes;
  double cutoff;
  int selection_limit;
  at::ScalarType coord_dtype;
  at::ScalarType edge_dtype;
  bool reads_displacements = false;
  bool reads_sources = false;

  // The int64 program indices own their storage even when the CPU upload
  // borrows a temporary host vector for the extended source rows.
  static std::pair<at::Tensor, at::Tensor> upload(SkinTopology topology,
                                                  const torch::Device& device) {
    const auto [index, images] = uploadSkinTopology(topology, device);
    return {index.to(at::kLong), images.to(at::kLong)};
  }

  // Expand physical candidates at rebuild time. Local real and virtual
  // blocks precede the corresponding ghost blocks. Site numbers in the
  // extended frame break distance ties, independently of the owner map.
  static std::pair<at::Tensor, at::Tensor> upload(SkinTopology topology,
                                                  const torch::Device& device,
                                                  std::int64_t owned,
                                                  std::int64_t total) {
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
    const auto order = at::argsort(extended, /*stable=*/true);
    return {at::stack({expand(index.select(0, 0)), destinations})
                .index_select(1, order),
            extended.index_select(0, order)};
  }

  // Physical positions and moments include images, whereas count covers
  // only the nodes retained for message passing and output reduction.
  // Passing moments and per-type scales selects the paired site layout.
  RankedGraphTensorPack assemble(const at::Tensor& index,
                                 const at::Tensor& images,
                                 const at::Tensor& positions,
                                 const at::Tensor& types,
                                 std::int64_t count,
                                 std::int64_t owned,
                                 const at::Tensor& spin = {},
                                 const at::Tensor& scale = {}) const {
    const bool paired = spin.defined();
    auto sites = positions;
    auto species = types;
    if (paired) {
      const auto shift = spin * scale.index_select(0, types).unsqueeze(1);
      sites = pack_sites(positions, positions + shift, owned);
      species = pack_sites(types, types + ntypes, owned);
      count *= 2;
    }
    RankedGraphTensorPack graph;
    const auto local = paired ? 2 * owned : owned;
    graph.atype = species.narrow(0, 0, count);
    graph.n_node = at::full({1}, count, types.options());
    graph.n_local =
        local == count ? graph.n_node : at::full({1}, local, types.options());

    // Rank in the search precision. Round each endpoint to model precision
    // before subtraction, retaining the unrounded image for mixed consumers.
    const auto ids = select(index, images, sites, graph.atype, local, paired);
    graph.edge_index = index.index_select(1, ids);
    const auto src = images.index_select(0, ids);
    const auto dst = graph.edge_index.select(0, 1);
    graph.edge_mask = at::ones_like(ids, ids.options().dtype(at::kBool));
    if (paired) {
      // A rejected site occupies its slot in all shorter prefixes.
      graph.edge_mask = applyPairExclusion(graph.edge_index, graph.edge_mask,
                                           graph.atype, exclusions, 2 * ntypes);
    }
    graph.centers = sites.narrow(0, 0, count).to(coord_dtype);
    const auto source = sites.index_select(0, src).to(coord_dtype);
    const auto center = graph.centers.index_select(0, dst);
    graph.edge_vec = source.to(edge_dtype) - center.to(edge_dtype);
    if (reads_sources) {
      graph.sources = source;
    }
    if (reads_displacements) {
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

  at::Tensor select(const at::Tensor& index,
                    const at::Tensor& images,
                    const at::Tensor& sites,
                    const at::Tensor& types,
                    std::int64_t local,
                    bool paired) const {
    if (selection_limit == 0 || images.numel() == 0) {
      return at::empty({0}, images.options());
    }
    const auto dst = index.select(0, 1);
    const auto delta =
        sites.index_select(0, images) - sites.index_select(0, dst);
    const auto distance = at::linalg_vector_norm(delta, 2, {-1});
    auto valid = distance <= cutoff;
    if (paired) {
      valid.logical_and_(images != dst);
    } else {
      // Physical host lists are candidates. Excluded neighbors vacate
      // their slots before the mixed limit is applied.
      valid = applyPairExclusion(index, valid, types, exclusions, ntypes);
    }
    // Two stable sorts preserve the candidate order within equal-distance
    // groups. Keeping rejected edges at the end of each row lets the final
    // compaction use just one dynamic extent on the device.
    distance.masked_fill_(~valid, std::numeric_limits<double>::infinity());
    const auto by_distance = at::argsort(distance, /*stable=*/true);
    const auto destinations = dst.index_select(0, by_distance);
    const auto by_center = at::argsort(destinations, /*stable=*/true);
    const auto order = by_distance.index_select(0, by_center);
    const auto sorted = destinations.index_select(0, by_center);
    const auto starts =
        at::searchsorted(sorted, at::arange(local, sorted.options()));
    const auto rank = at::arange(order.size(0), order.options()) -
                      starts.index_select(0, sorted);
    const auto keep = (rank < selection_limit) & valid.index_select(0, order);
    return order.index_select(0, at::nonzero(keep).flatten());
  }
};

}  // namespace deepmd::ptexpt
