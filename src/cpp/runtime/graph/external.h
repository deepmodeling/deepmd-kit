// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <tuple>
#include <utility>
#include <vector>

#include "graph/ranked.h"
#include "host/frame.h"

namespace deepmd::runtime {

// The host age describes candidate rows in the original atom order. Their
// compact indices, image owners and node counts share a shorter lifetime
// whenever a type enters or leaves the model's set of elements.
struct ExternalTopology {
  SkinTopology host;
  at::Tensor index, images, owners;
  at::Tensor nodes, local;

  template <typename T>
  void prepare(const ExternalFrame<T>& frame,
               const InputNlist& list,
               int nghost,
               int ago,
               const ProgramMetadata& program,
               const torch::Device& device,
               bool exchange) {
    const bool distributed = list.nprocs > 1;
    const bool fold = !program.bounded && !distributed;
    const bool read_owner = program.reads_owner && !exchange;
    const auto* mapping = (fold || read_owner) ? list.mapping : nullptr;
    const bool filtered = frame.original.size() != frame.selected.size();
    // The unfiltered selection is the identity, determined by its extents.
    if (ago != 0 && owned_ == frame.owned && total_ == frame.total &&
        distributed_ == distributed && mask_ == list.mask &&
        (filtered ? selected_ == frame.selected : selected_.empty()) &&
        same_owners(mapping, frame.selected.size())) {
      return;
    }

    // An empty domain may observe a host rebuild without running a model.
    // Publish the new row identity only after all its resources are ready.
    *this = {};
    if (!frame.total && !(program.bounded && exchange)) {
      return;
    }
    const bool paired = program.spin_scheme == SpinScheme::Virtual;
    const auto layout =
        paired ? SourceRows::Paired
               : (fold ? SourceRows::Folded : SourceRows::Extended);
    auto skin = frame.skin(list, nghost, layout, program.reciprocal);
    if (program.bounded) {
      std::tie(index, images) =
          paired ? RankedGraph::upload(std::move(skin), device, frame.owned,
                                       frame.total)
                 : RankedGraph::upload(std::move(skin), device);
      if (read_owner) {
        owners = frame.owner_index(list, device);
      }
    } else {
      const auto options = torch::dtype(torch::kInt64).device(device);
      nodes = torch::full({1}, skin.node_count, options);
      local = distributed ? torch::full({1}, frame.owned, options) : nodes;
      if (program.canonical && device.is_cuda()) {
        std::tie(index, images) = uploadSkinTopology(skin, device);
      } else {
        host = std::move(skin);
      }
    }
    if (filtered) {
      selected_ = frame.selected;
    }
    if (mapping) {
      mapping_.assign(mapping, mapping + frame.selected.size());
    }
    mask_ = list.mask;
    distributed_ = distributed;
    total_ = frame.total;
    owned_ = frame.owned;
  }

 private:
  bool same_owners(const int* mapping, std::size_t size) const {
    if (!mapping) {
      return mapping_.empty();
    }
    return mapping_.size() == size &&
           std::equal(mapping_.begin(), mapping_.end(), mapping);
  }

  int owned_ = -1, total_ = 0, mask_ = 0;
  bool distributed_ = false;
  std::vector<int> selected_, mapping_;
};

}  // namespace deepmd::runtime
