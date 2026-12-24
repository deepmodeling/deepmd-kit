// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <optional>
#include <string>
#include <vector>

#include "graph_replay.h"
#include "local_node_extent.h"

namespace deepmd {
namespace ptexpt {
namespace {

// Python owns the package and its constants. The dispatcher enters the
// producer, model and consumer only for eager execution and graph capture.
class GraphSession : public torch::CustomClassHolder {
 public:
  GraphSession(std::vector<std::int64_t> types,
               c10::Dict<std::string, double> profile) {
    if (!profile.empty()) {
      plan_.emplace([&](const char* key) { return profile.at(key); });
    }
    species_.types = std::move(types);
  }

  void run(const at::Tensor& local,
           std::int64_t nodes,
           std::int64_t edges,
           std::int64_t generation,
           std::int64_t virial,
           bool replayable) {
    TORCH_CHECK(local.is_cuda() && local.scalar_type() == at::kLong &&
                    local.dim() == 1 && local.numel() > 0 &&
                    local.is_contiguous() && nodes > 0 && edges >= 2,
                "Expected CUDA frame counts and at least two edge slots");
    TORCH_CHECK(virial >= 0 && virial <= 2,
                "Expected no virial, global virial or atomic virial");
    const c10::cuda::CUDAGuard guard(local.device());
    if (frames_ != local.numel() || nodes_ != nodes || edges_ != edges) {
      replay_.invalidate();
      checkpoint_ =
          plan_ && plan_->use_checkpoint(local.get_device(), nodes, edges);
      workspace_.ready = false;
      workspace_.panel_bytes = 0;
      workspace_.replayable = true;
      frames_ = local.numel();
      nodes_ = nodes;
      edges_ = edges;
    }

    const auto evaluate = [&] {
      const LocalNodeExtent extent(local.data_ptr(), nodes,
                                   static_cast<LocalNodeExtent::Virial>(virial),
                                   &species_);
      const CanonicalWorkspace::Binding binding(local.data_ptr(), &workspace_);
      static const auto submit =
          c10::Dispatcher::singleton()
              .findSchemaOrThrow("deepmd::_graph_submit", "")
              .typed<void(const at::Tensor&, bool)>();
      submit.call(local, checkpoint_);
    };

    // A host-backed history cannot be replayed. The warmup determines the
    // storage policy before the first capture of a layout.
    if (replayable && workspace_.replayable) {
      replay_.run({generation, frames_, nodes, edges, virial},
                  local.get_device(), evaluate);
    } else {
      replay_.invalidate();
      evaluate();
    }
  }

 private:
  std::int64_t frames_ = 0;
  std::int64_t nodes_ = 0;
  std::int64_t edges_ = 0;
  std::optional<GraphMemoryPlan> plan_;
  bool checkpoint_ = false;
  LocalNodeExtent::Species species_;
  CanonicalWorkspace workspace_;
  GraphReplay replay_;
};
}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def("_graph_submit(Tensor n_local, bool checkpoint) -> ()");
  library.class_<GraphSession>("GraphSession")
      .def(torch::init<std::vector<std::int64_t>,
                       c10::Dict<std::string, double>>())
      .def("run", &GraphSession::run);
}
}  // namespace ptexpt
}  // namespace deepmd
