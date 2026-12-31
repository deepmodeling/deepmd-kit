// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "DeepBaseModel.h"

namespace deepmd {
namespace detail {

// Only the backend knows whether this frame needs an exchange. The caller
// keeps its original error and signals rejection at the next pending vote.
struct DomainFailure {
  const InputNlist& list;
  bool device_edges;

  DeepBaseModelBackend* discard(const DeepBaseModel& model) const {
    auto* backend = model.dpbase.get();
    return backend && backend->discard_input(list, device_edges) ? backend
                                                                 : nullptr;
  }

  void report(const DeepBaseModel& model) const {
    if (auto* participant = discard(model)) {
      participant->reject_input(list);
    }
  }

  void report(const DeepBaseModelDevi& ensemble,
              std::size_t submitted = 0) const {
    const auto& members = ensemble.dpbases;
    // The last submitted member has already voted if it participates.
    // Every later member may have missed a neighbor list rebuild.
    const bool voted = submitted && discard(*members[submitted - 1]);
    DeepBaseModelBackend* pending = nullptr;
    for (std::size_t i = submitted; i < members.size(); ++i) {
      auto* participant = discard(*members[i]);
      if (!pending) {
        pending = participant;
      }
    }
    if (!voted && pending) {
      pending->reject_input(list);
    }
  }
};

}  // namespace detail
}  // namespace deepmd
