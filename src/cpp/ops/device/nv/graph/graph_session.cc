// SPDX-License-Identifier: LGPL-3.0-or-later
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/custom_class.h>
#include <torch/library.h>

#include <optional>
#include <string>
#include <vector>

#include "device/nv/registration.h"
#include "device/nv/workspace/graph_replay.h"
#include "workspace/local_node_extent.h"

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

  // TorchBind releases the Python interpreter lock during a method call.
  // Retire the graph and workspace here, before the last Python reference
  // disappears. Another thread can hold the capture lock while calling Python.
  void release() {
    replay_.invalidate();
    if (workspace_.allocated()) {
      done_.synchronize();
    }
    workspace_ = {};
    frames_ = 0;
  }

  // Independent batches use the archive's main program and transient storage.
  // A participating operator may report its peak workspace fraction.
  // Zero means no estimate is available.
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
    if (resize) {
      // Reclaim the field solver's mesh before budgeting the next layout.
      release();
      checkpoint_ =
          plan_ && plan_->use_checkpoint(local.get_device(), nodes, edges);
      frames_ = local.numel();
      nodes_ = nodes;
      edges_ = edges;
    } else if (forces_ != forces) {
      // Energy and derivative plans share the field allocation. Only the
      // descriptor layout depends on the presence of adjoints.
      replay_.invalidate();
      workspace_.invalidate_layout();
    }
    forces_ = forces;

    const auto evaluate = [&] {
      const CanonicalWorkspace::Binding binding(local.data_ptr(), &workspace_);
      submit_graph(local, nodes, request, checkpoint_, &species_);
    };

    // Replay requires both the caller and the workspace to permit capture.
    // A workspace that uses host callbacks must disable replay during warmup.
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

void register_cuda_graph_session(torch::Library& definitions) {
  definitions.def("_graph_submit(Tensor n_local, bool checkpoint) -> ()");
  definitions.class_<GraphSession>("GraphSession")
      .def(torch::init<std::vector<std::int64_t>,
                       c10::Dict<std::string, double>>())
      .def_static("submit", &GraphSession::submit)
      .def("release", &GraphSession::release)
      .def("run", &GraphSession::run);
}
}  // namespace runtime
}  // namespace deepmd
