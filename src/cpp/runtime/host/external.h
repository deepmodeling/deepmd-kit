// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <tuple>
#include <utility>
#include <vector>

#include "../../ops/torch/comm/communicator.h"
#include "graph/ranked.h"
#include "host/frame.h"

namespace deepmd::runtime {

// The host age describes candidate rows in the original atom order. Their
// compact indices, image owners and node counts share a shorter lifetime
// whenever a type enters or leaves the model's set of elements.
struct ExternalTopology {
  SkinTopology host;
  border::PacketCounts packets;
  at::Tensor index, images, owners, centers;
  at::Tensor nodes, local;

  // An invalid row identity prevents reuse without releasing device storage
  // until the next preparation. Even an empty domain has a nonnegative size.
  void invalidate() { owned_ = -1; }

  template <typename T>
  void prepare(const ExternalFrame<T>& frame,
               const InputNlist& list,
               int nghost,
               const ProgramMetadata& program,
               const torch::Device& device,
               SourceRows layout,
               bool separate) {
    const bool read_owner = program.reads_owner && !separate && frame.total;
    const auto* mapping =
        (layout == SourceRows::Folded || read_owner) ? list.mapping : nullptr;
    const bool filtered = frame.original.size() != frame.selected.size();
    // The unfiltered selection is the identity, determined by its extents.
    if (owned_ == frame.owned && total_ == frame.total && layout_ == layout &&
        owners.defined() == read_owner && mask_ == list.mask &&
        (filtered ? selected_ == frame.selected : selected_.empty()) &&
        same_owners(mapping, frame.selected.size())) {
      if (mapping) {
        frame.check_image_types(mapping);
      }
      return;
    }

    // An empty domain may observe a host rebuild without running a model.
    // Publish the new row identity only after all its resources are ready.
    *this = {};
    if (frame.total || (program.bounded && separate)) {
      build(frame, list, nghost, program, device, layout, read_owner);
    }
    if (filtered) {
      selected_ = frame.selected;
    }
    if (mapping) {
      mapping_.assign(mapping, mapping + frame.selected.size());
    }
    mask_ = list.mask;
    layout_ = layout;
    total_ = frame.total;
    owned_ = frame.owned;
  }

 private:
  template <typename T>
  void build(const ExternalFrame<T>& frame,
             const InputNlist& list,
             int nghost,
             const ProgramMetadata& program,
             const torch::Device& device,
             SourceRows layout,
             bool read_owner) {
    auto skin = frame.skin(list, nghost, layout, program.reciprocal);
    if (program.bounded) {
      std::tie(index, images) =
          layout == SourceRows::Paired
              ? RankedGraph::upload(std::move(skin), device, frame.owned,
                                    frame.total)
              : RankedGraph::upload(std::move(skin), device);
      if (read_owner) {
        owners = frame.owner_index(list, device);
      }
    } else {
      const auto options = torch::dtype(torch::kInt64).device(device);
      nodes = torch::full({1}, skin.node_count, options);
      local = layout == SourceRows::Folded
                  ? nodes
                  : torch::full({1}, frame.owned, options);
      if (program.canonical && device.is_cuda()) {
        std::tie(index, images) = upload_skin_topology(skin, device);
        if (!skin.center_ext.empty()) {
          centers = torch::tensor(skin.center_ext, torch::kInt32).to(device);
        }
      } else {
        host = std::move(skin);
      }
    }
  }

  bool same_owners(const int* mapping, std::size_t size) const {
    if (!mapping) {
      return mapping_.empty();
    }
    return mapping_.size() == size &&
           std::equal(mapping_.begin(), mapping_.end(), mapping);
  }

  int owned_ = -1, total_ = 0, mask_ = 0;
  SourceRows layout_ = SourceRows::Folded;
  std::vector<int> selected_, mapping_;
};

}  // namespace deepmd::runtime
