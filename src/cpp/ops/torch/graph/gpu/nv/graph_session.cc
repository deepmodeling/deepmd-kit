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
namespace runtime {
namespace {

LocalNodeExtent::Tally check_request(const at::Tensor& local,
                                     std::int64_t nodes,
                                     std::int64_t tally) {
  TORCH_CHECK(
      local.is_cuda() && local.scalar_type() == at::kLong && local.dim() == 1 &&
          local.numel() > 0 && local.is_contiguous() && nodes > 0,
      "Expected contiguous CUDA frame counts and a positive node count");
  TORCH_CHECK(tally >= 0 &&
                  tally <= static_cast<int>(LocalNodeExtent::Tally::EnergyOnly),
              "Expected forces, global virial, atomic virial or energy only");
  return static_cast<LocalNodeExtent::Tally>(tally);
}

void submit_graph(const at::Tensor& local,
                  std::int64_t nodes,
                  LocalNodeExtent::Tally request,
                  bool checkpoint,
                  LocalNodeExtent::Species* species = nullptr) {
  const LocalNodeExtent extent(local.data_ptr(), nodes, request, species);
  static const auto submit = c10::Dispatcher::singleton()
                                 .findSchemaOrThrow("deepmd::_graph_submit", "")
                                 .typed<void(const at::Tensor&, bool)>();
  submit.call(local, checkpoint);
}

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

  ~GraphSession() override {
    // A direct submission can still use the field buffer after it retires
    // a graph. The runtime event also outlives a destroyed caller stream.
    if (workspace_.allocated() && done_.isCreated()) {
      cudaEventSynchronize(done_.event());
    }
  }

  // Independent batches use the archive's main program and transient storage.
  static double submit(const at::Tensor& local,
                       std::int64_t nodes,
                       std::int64_t tally) {
    const auto request = check_request(local, nodes, tally);
    const c10::cuda::CUDAGuard guard(local.device());
    double fraction = 0.;
    const CanonicalWorkspaceFraction usage(local.data_ptr(), &fraction);
    submit_graph(local, nodes, request, false);
    return fraction;
  }

  void run(const at::Tensor& local,
           std::int64_t nodes,
           std::int64_t edges,
           std::int64_t generation,
           std::int64_t tally,
           bool replayable) {
    const auto request = check_request(local, nodes, tally);
    TORCH_CHECK(edges >= 2, "Expected at least two edge slots");
    TORCH_CHECK(device_ < 0 || device_ == local.get_device(),
                "A graph session cannot span multiple CUDA devices");
    device_ = local.get_device();
    const c10::cuda::CUDAGuard guard(local.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(local.get_device());
    const DrainOnError drain(stream.stream());
    const bool forces = LocalNodeExtent::forces(request);
    const bool resize =
        frames_ != local.numel() || nodes_ != nodes || edges_ != edges;
    if (resize || forces_ != forces) {
      replay_.invalidate();
      if (resize) {
        // The field solver can retain a large mesh allocation across calls.
        // Reclaim it before estimating the next layout's memory budget.
        if (workspace_.allocated()) {
          done_.synchronize();
        }
        workspace_ = {};
        checkpoint_ =
            plan_ && plan_->use_checkpoint(local.get_device(), nodes, edges);
        frames_ = local.numel();
        nodes_ = nodes;
        edges_ = edges;
      } else {
        // Energy and derivative plans share the field allocation. Only the
        // descriptor layout depends on the presence of adjoints.
        workspace_.ready = false;
        workspace_.panel_bytes = 0;
        workspace_.replayable = true;
      }
      forces_ = forces;
    }

    const auto evaluate = [&] {
      const CanonicalWorkspace::Binding binding(local.data_ptr(), &workspace_);
      submit_graph(local, nodes, request, checkpoint_, &species_);
    };

    // A host-backed history cannot be replayed. The warmup determines the
    // storage policy before the first capture of a layout.
    if (replayable && workspace_.replayable) {
      replay_.run({generation, frames_, nodes, edges, tally},
                  local.get_device(), evaluate);
    } else {
      replay_.invalidate();
      evaluate();
    }
    done_.record(stream);
  }

 private:
  int device_ = -1;
  std::int64_t frames_ = 0;
  std::int64_t nodes_ = 0;
  std::int64_t edges_ = 0;
  bool forces_ = false;
  std::optional<GraphMemoryPlan> plan_;
  bool checkpoint_ = false;
  LocalNodeExtent::Species species_;
  CanonicalWorkspace workspace_;
  at::cuda::CUDAEvent done_;
  GraphReplay replay_{done_};
};
}  // namespace

TORCH_LIBRARY_FRAGMENT(deepmd, library) {
  library.def("_graph_submit(Tensor n_local, bool checkpoint) -> ()");
  library.class_<GraphSession>("GraphSession")
      .def(torch::init<std::vector<std::int64_t>,
                       c10::Dict<std::string, double>>())
      .def_static("submit", &GraphSession::submit)
      .def("run", &GraphSession::run);
}
}  // namespace runtime
}  // namespace deepmd
