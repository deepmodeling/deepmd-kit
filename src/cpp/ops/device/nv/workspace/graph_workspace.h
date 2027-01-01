// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <memory>
#include <optional>

#include "branch.h"
#include "device/nv/workspace/cuda_execution_stream.h"
#include "workspace.h"
#include "workspace/local_node_extent.h"

namespace deepmd::runtime {
struct PersistentAllocation;
}

namespace deepmd::workspace {

// A canonical session serializes submissions on the active device and
// retires all graphs borrowing the layout before another eager reservation.
// The operator can keep its layout alongside these resources in a subclass.
class GraphWorkspace : public CanonicalWorkspace::Storage {
 public:
  GraphWorkspace();
  ~GraphWorkspace() override;

  // Planning and reservation run only in the eager warmup. The budget
  // includes the storage that this session can reuse for the next layout.
  Index budget() const;
  void reserve(Index bytes, bool parallel, size_t persisting_bytes);

  WorkspaceArena arena() const;

  // Call immediately after the producer kernel. The window applies only
  // to the captured node, leaving stream attributes and other nodes intact.
  void persist_output(cudaStream_t stream, void* base, size_t bytes) const;

  // Both submissions read the state at entry and write disjoint storage.
  // Recording the fork before the first submission permits overlap without
  // starting the second branch if the first submission fails.
  template <class First, class Second>
  void parallel(First first, Second second) {
    const auto caller = c10::cuda::getCurrentCUDAStream(device_);
    if (!branch_) {
      first(caller.stream());
      second(caller.stream());
      return;
    }
    const auto side = branch_->get();
    enqueue_branch(
        side, ready_, complete_, [&] { second(side.stream()); },
        [&] { first(caller.stream()); }, BranchOrder::CallerFirst);
  }

 private:
  struct CacheReservation;
  const c10::DeviceIndex device_;
  std::unique_ptr<runtime::PersistentAllocation> buffer_;
  Index bytes_ = 0;
  std::optional<ExecutionStream> branch_;
  at::cuda::CUDAEvent ready_, complete_;
  std::unique_ptr<CacheReservation> cache_;
};

}  // namespace deepmd::workspace
