// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "graph/assembly.h"

namespace deepmd::runtime {

// Orient a pair by its physical endpoints. Atom order breaks ties only
// between coincident owners.
template <typename T>
auto reciprocal_position(const std::vector<T>& coord, int row) {
  const auto* xyz = coord.data() + 3 * static_cast<std::size_t>(row);
  return std::tuple{xyz[0], xyz[1], xyz[2], row};
}

/** Match equal-size image lists of opposite directions for one node pair.
 * Displacements are recomputed in double precision from the original
 * coordinates, avoiding edge-sized geometry storage. Their tolerance includes
 * the input rounding of all four coordinates: epsilon(Value) times their
 * absolute values bounds cancellation in two independently rounded images.
 */
template <typename Value>
inline bool reciprocal_images_match(const size_t* forward,
                                    const size_t* reverse,
                                    size_t count,
                                    const std::vector<std::int32_t>& centers,
                                    const std::vector<std::int32_t>& images,
                                    const std::vector<Value>& coord,
                                    std::vector<size_t>& owner) {
  const auto opposite = [&](size_t a, size_t b) {
    for (size_t axis = 0; axis < 3; ++axis) {
      const double ac = coord[3 * static_cast<size_t>(centers[a]) + axis];
      const double an = coord[3 * static_cast<size_t>(images[a]) + axis];
      const double bc = coord[3 * static_cast<size_t>(centers[b]) + axis];
      const double bn = coord[3 * static_cast<size_t>(images[b]) + axis];
      const double av = an - ac, bv = bn - bc;
      if (!std::isfinite(av) || !std::isfinite(bv)) {
        throw deepmd_exception(
            "multi-block DPA4C requires finite edge displacements");
      }
      if (a == b && av != 0.) {
        return false;
      }
      const double eps = std::numeric_limits<Value>::epsilon();
      const double rounding = eps * std::abs(ac) + eps * std::abs(an) +
                              eps * std::abs(bc) + eps * std::abs(bn);
      if (std::abs(av + bv) >
          2e-6 * (1.0 + std::max(std::abs(av), std::abs(bv))) + rounding) {
        return false;
      }
    }
    return true;
  };
  if (std::equal(forward, forward + count, reverse, opposite)) {
    owner.resize(count);
    std::iota(owner.begin(), owner.end(), 0);
    return true;
  }
  // Tolerance is not a strict ordering. Augmenting paths match images
  // one-to-one even when several candidates fit, preserving multiplicities.
  std::vector<std::vector<size_t>> adjacent(count);
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < count; ++j) {
      if (opposite(forward[i], reverse[j])) {
        adjacent[i].push_back(j);
      }
    }
  }
  owner.assign(count, count);
  std::function<bool(size_t, std::vector<bool>&)> augment =
      [&](size_t node, std::vector<bool>& seen) {
        for (const size_t target : adjacent[node]) {
          if (seen[target]) {
            continue;
          }
          seen[target] = true;
          if (owner[target] == count || augment(owner[target], seen)) {
            owner[target] = node;
            return true;
          }
        }
        return false;
      };
  for (size_t node = 0; node < count; ++node) {
    std::vector<bool> seen(count, false);
    if (!augment(node, seen)) {
      return false;
    }
  }
  return true;
}

// A self-image matching permutes one list. Traverse each cycle in pairs
// so neither direction is consumed twice, even with duplicate translations.
template <typename Pair>
void pair_self_images(const size_t* edges,
                      std::vector<size_t>& owner,
                      Pair pair) {
  const auto count = owner.size();
  for (size_t i = 0; i < count; ++i) {
    size_t j = i;
    while (owner[j] != count) {
      const size_t k = owner[j], next = owner[k];
      if (next == count) {
        throw deepmd_exception(
            "Periodic self images require disjoint reverse pairs.");
      }
      if (j != k) {
        pair(edges[j], edges[k]);
      }
      owner[j] = owner[k] = count;
      j = next;
    }
  }
}

/** Pair the edges at a single-domain list rebuild without reordering rows.
 * Two stable counting passes group unordered local node pairs and separate
 * their directions in linear time. Equal direction counts and
 * a one-to-one displacement match establish reciprocity, including duplicate
 * periodic images. Self-image edges match against their own negated group.
 * The topology builder validates the local-owner mapping before this check.
 * Domain-decomposed lists are checked by their producer across ranks instead.
 */
template <typename Value>
inline void pair_reciprocal_nlist(SkinTopology& topology,
                                  const std::vector<Value>& coord) {
  const auto nodes = static_cast<size_t>(topology.node_count);
  const auto& sources = topology.source_node;
  auto& images = topology.source_ext;
  std::vector<std::int32_t> centers(images.size());
  const auto endpoints = [&](size_t e) {
    return std::minmax(centers[e], sources[e]);
  };
  const auto upper = [&](size_t e) {
    return 2 * static_cast<size_t>(endpoints(e).second) +
           (centers[e] > sources[e]);
  };
  // Sort only the original edge indices. The upper endpoint and direction
  // form the minor key. Count both histograms before either scatter.
  std::vector<size_t> hi(2 * nodes + 1), lo(nodes + 1);
  for (int i = 0; i < topology.node_count; ++i) {
    for (auto e = topology.row_ptr[i]; e < topology.row_ptr[i + 1]; ++e) {
      centers[e] = i;
      ++hi[upper(e) + 1];
      ++lo[endpoints(e).first + 1];
    }
  }
  std::partial_sum(hi.begin(), hi.end(), hi.begin());
  std::partial_sum(lo.begin(), lo.end(), lo.begin());
  std::vector<size_t> edges(lo.back());
  {
    std::vector<size_t> by_upper(hi.back());
    for (size_t e = 0; e < images.size(); ++e) {
      by_upper[hi[upper(e)]++] = e;
    }
    for (const auto e : by_upper) {
      edges[lo[endpoints(e).first]++] = e;
    }
  }
  // Reverse geometry uses the exact same endpoints in opposite order.
  // This keeps both directions on the same side of the cutoff at every
  // step, including after the host reuses its neighbor list.
  const auto pair = [&](size_t a, size_t b) {
    if (centers[a] == images[b] && centers[b] == images[a]) {
      return;
    }
    const bool self = centers[a] == centers[b];
    if (reciprocal_position(coord, self ? images[a] : centers[a]) <
        reciprocal_position(coord, self ? images[b] : centers[b])) {
      std::swap(a, b);
    }
    centers[b] = images[a];
    images[b] = centers[a];
  };
  const bool periodic = coord.size() > 3 * nodes;
  std::vector<size_t> owner;
  for (size_t begin = 0; begin < edges.size();) {
    const auto nodes_pair = endpoints(edges[begin]);
    size_t end = begin + 1;
    while (end < edges.size() && endpoints(edges[end]) == nodes_pair) {
      ++end;
    }
    const bool self = nodes_pair.first == nodes_pair.second;
    size_t split = begin;
    if (!self) {
      while (split < end && centers[edges[split]] == nodes_pair.first) {
        ++split;
      }
    }
    const size_t count = end - split;
    if ((!self && count != split - begin) ||
        !reciprocal_images_match(edges.data() + begin, edges.data() + split,
                                 count, centers, images, coord, owner)) {
      throw deepmd_exception(
          "multi-block DPA4C requires a globally bidirectional graph: "
          "each edge must have a reverse edge with opposite displacement");
    }
    if (self) {
      pair_self_images(edges.data() + begin, owner, pair);
    } else if (periodic) {
      for (size_t i = 0; i < count; ++i) {
        pair(edges[begin + owner[i]], edges[split + i]);
      }
    }
    begin = end;
  }
  if (periodic) {
    topology.center_ext = std::move(centers);
  }
}

// A cell search may admit only one of two independently rounded images.
// Generate both directions from the same orientation as the external list.
template <typename T>
SkinTopology reciprocal_skin(const SkinTopology& input,
                             const std::vector<T>& coord) {
  SkinTopology skin;
  const auto n = input.node_count;
  skin.node_count = n;
  const auto visit = [&](auto emit) {
    for (int i = 0; i < n; ++i) {
      const auto center = reciprocal_position(coord, i);
      for (auto e = input.row_ptr[i]; e < input.row_ptr[i + 1]; ++e) {
        const int j = input.source_node[e], image = input.source_ext[e];
        if (i == j ? reciprocal_position(coord, image) < center
                   : center < reciprocal_position(coord, j)) {
          continue;
        }
        emit(i, j, i, image);
        emit(j, i, image, i);
      }
    }
  };
  skin.row_ptr.resize(n + 1);
  visit([&](int i, int, int, int) { ++skin.row_ptr[i + 1]; });
  std::partial_sum(skin.row_ptr.begin(), skin.row_ptr.end(),
                   skin.row_ptr.begin());
  const auto edges = skin.row_ptr.back();
  skin.center_ext.resize(edges);
  skin.source_ext.resize(edges);
  skin.source_node.resize(edges);
  auto cursor = skin.row_ptr;
  visit([&](int i, int j, int center, int image) {
    const auto e = cursor[i]++;
    skin.source_node[e] = j;
    skin.center_ext[e] = center;
    skin.source_ext[e] = image;
  });
  return skin;
}

}  // namespace deepmd::runtime
