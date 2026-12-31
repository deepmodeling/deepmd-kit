// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

constexpr double kImageTolerance = 2e-6;

// A self-image group has a common center, so ordering the images orders
// their displacements. Negation reverses this order, including repeated
// translations. Verify each proposed pair because roundoff can reorder
// images that are close in a leading component.
template <typename Value, class Opposite>
bool pair_sorted_self_images(size_t* edges,
                             size_t count,
                             const std::vector<std::int32_t>& images,
                             const std::vector<Value>& coord,
                             std::vector<size_t>& owner,
                             Opposite opposite) {
  std::vector<std::pair<std::array<Value, 3>, size_t>> order(count);
  for (size_t i = 0; i < count; ++i) {
    const auto idx = 3 * static_cast<size_t>(images[edges[i]]);
    std::copy_n(coord.data() + idx, 3, order[i].first.begin());
    order[i].second = edges[i];
  }
  std::sort(order.begin(), order.end());
  for (size_t i = 0; i < count; ++i) {
    edges[i] = order[i].second;
  }
  double residual = 0.;
  for (size_t i = 0; i < (count + 1) / 2; ++i) {
    if (!opposite(edges[i], edges[count - 1 - i], &residual)) {
      return false;
    }
  }
  // Any two distinct positions differ by at least the smallest gap at
  // the first unequal coordinate of adjacent keys. Below half this gap
  // each reverse is strictly closer than any other distinct image.
  if (residual > 0.) {
    for (size_t i = 1; i < count; ++i) {
      const auto& a = order[i - 1].first;
      const auto& b = order[i].first;
      const auto gap = std::mismatch(a.begin(), a.end(), b.begin());
      if (gap.first != a.end() && *gap.second - *gap.first <= 2 * residual) {
        return false;
      }
    }
  }
  owner.resize(count);
  std::iota(owner.rbegin(), owner.rend(), size_t{0});
  return true;
}

// The two directions of a self-image pair belong to the same list. A
// permutation from a bipartite matching can contain odd cycles and need
// not define disjoint pairs. Find alternating paths on the images
// themselves, contracting odd cycles as in Edmonds' matching algorithm.
inline bool match_image_pairs(const std::vector<std::vector<size_t>>& adjacent,
                              std::vector<size_t>& mate) {
  const auto n = adjacent.size();
  mate.assign(n, n);
  std::vector<size_t> base(n), parent(n), queue;
  std::vector<bool> outer(n), marked(n);
  const auto ascend = [&](size_t i) { return base[parent[mate[i]]]; };
  const auto contract = [&](size_t a, size_t b) {
    // The paths from the two even-depth vertices to their lowest common
    // ancestor, together with their joining edge, form the odd cycle.
    std::fill(marked.begin(), marked.end(), false);
    for (auto i = base[a];; i = ascend(i)) {
      marked[i] = true;
      if (mate[i] == n) {
        break;
      }
    }
    auto common = base[b];
    while (!marked[common]) {
      common = ascend(common);
    }
    // Either side can become the augmenting path. Record both directions
    // in the original indices so expansion needs no separate traversal.
    std::fill(marked.begin(), marked.end(), false);
    const auto trace = [&](size_t i, size_t next) {
      while (base[i] != common) {
        marked[base[i]] = marked[base[mate[i]]] = true;
        parent[i] = next;
        next = mate[i];
        i = parent[next];
      }
    };
    trace(a, b);
    trace(b, a);
    for (size_t i = 0; i < n; ++i) {
      if (marked[base[i]]) {
        base[i] = common;
        if (!outer[i]) {
          outer[i] = true;
          queue.push_back(i);
        }
      }
    }
  };

  for (size_t root = 0; root < n; ++root) {
    if (mate[root] != n) {
      continue;
    }
    std::iota(base.begin(), base.end(), 0);
    std::fill(parent.begin(), parent.end(), n);
    std::fill(outer.begin(), outer.end(), false);
    queue.assign(1, root);
    outer[root] = true;
    for (size_t head = 0; head < queue.size() && mate[root] == n; ++head) {
      const auto a = queue[head];
      for (auto b : adjacent[a]) {
        if (base[a] == base[b] || mate[a] == b) {
          continue;
        }
        if (outer[b]) {
          contract(a, b);
        } else if (parent[b] == n) {
          parent[b] = a;
          if (mate[b] == n) {
            while (b != n) {
              const auto p = parent[b], next = mate[p];
              mate[p] = b;
              mate[b] = p;
              b = next;
            }
            break;
          }
          outer[mate[b]] = true;
          queue.push_back(mate[b]);
        }
      }
    }
    if (mate[root] == n) {
      return false;
    }
  }
  return true;
}

/** Match equal-size image lists of opposite directions for one node pair.
 * Displacements are recomputed in double precision from the original
 * coordinates without reordering the original neighbor rows.
 * The tolerance includes the rounding of all four input coordinates.
 * Their absolute values times epsilon(Value) bound cancellation between
 * two independently rounded images.
 */
template <typename Value>
inline bool reciprocal_images_match(size_t* forward,
                                    const size_t* reverse,
                                    size_t count,
                                    const std::vector<std::int32_t>& centers,
                                    const std::vector<std::int32_t>& images,
                                    const std::vector<Value>& coord,
                                    std::vector<size_t>& owner) {
  const auto opposite = [&](size_t a, size_t b, double* residual = nullptr) {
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
      if (residual) {
        *residual = std::max(*residual, std::abs(av + bv));
      }
      if (std::abs(av + bv) >
          kImageTolerance * (1.0 + std::max(std::abs(av), std::abs(bv))) +
              rounding) {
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
  if (forward == reverse &&
      pair_sorted_self_images(forward, count, images, coord, owner, opposite)) {
    return true;
  }
  // Different owners define two disjoint lists. A single owner supplies
  // both directions. Pad an odd self group with one vertex that accepts
  // only an exact zero displacement, which is its own reverse.
  const bool self = forward == reverse;
  const size_t offset = self ? 0 : count;
  const size_t size = self ? count + count % 2 : 2 * count;
  std::vector<std::vector<size_t>> adjacent(size);
  std::vector<std::pair<double, size_t>> candidates;
  for (size_t i = 0; i < count; ++i) {
    candidates.clear();
    for (size_t j = 0; j < count; ++j) {
      double residual = 0.;
      if (opposite(forward[i], reverse[j], &residual)) {
        if (self && i == j) {
          if (size > count) {
            candidates.emplace_back(0., count);
            adjacent[count].push_back(i);
          }
        } else {
          candidates.emplace_back(residual, offset + j);
        }
      }
    }
    // Several translations can fit the coordinate uncertainty. Try the
    // smallest reverse residual first, independent of neighbor row order.
    std::sort(candidates.begin(), candidates.end());
    for (const auto& candidate : candidates) {
      adjacent[i].push_back(candidate.second);
    }
  }
  std::vector<size_t> mate;
  if (!match_image_pairs(adjacent, mate)) {
    return false;
  }
  owner.resize(count);
  for (size_t i = 0; i < count; ++i) {
    const auto j = mate[offset + i];
    owner[i] = j == count ? i : j;
  }
  return true;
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
    if (periodic) {
      for (size_t i = 0; i < count; ++i) {
        if (!self || i < owner[i]) {
          pair(edges[begin + owner[i]], edges[split + i]);
        }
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
                             const std::vector<T>& coord,
                             const std::vector<bool>& forward_images) {
  SkinTopology skin;
  const auto n = input.node_count;
  skin.node_count = n;
  const auto visit = [&](auto emit) {
    for (int i = 0; i < n; ++i) {
      const auto center = reciprocal_position(coord, i);
      for (auto e = input.row_ptr[i]; e < input.row_ptr[i + 1]; ++e) {
        const int j = input.source_node[e], image = input.source_ext[e];
        if (i == j ? !forward_images[image - n]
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
