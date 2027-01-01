// SPDX-License-Identifier: LGPL-3.0-or-later
#include "readout.h"

#include "device/nv/exchange/halo_plan.h"
#include "device/nv/long_range/domain_exchange.h"

namespace deepmd::long_range {

FieldResponse evaluate_interaction(
    const FrameInputs& frame,
    const std::function<FieldResponse(CanonicalWorkspace*)>& solve,
    const std::function<void()>& local) {
  auto* workspace =
      CanonicalWorkspace::Binding::lookup(frame.n_local.data_ptr());
  const auto local_work = [&] {
    if (local) {
      local();
    }
  };
  if (domain_count(frame.communicator) == 1) {
    auto response = solve(workspace);
    local_work();
    return response;
  }

  // Submit independent work before a host-blocking exchange. A prepared
  // partition runs the field on its border stream, which depends only on
  // the source projection. A raw communicator uses the submitting stream.
  at::cuda::CUDAEvent ready, complete;
  const auto* plan = domain_plan(frame.communicator);
  const auto side = plan ? border_stream(*plan) : frame.stream;
  FieldResponse response;
  enqueue_branch(
      side, ready, complete, [&] { response = solve(workspace); }, local_work,
      BranchOrder::CallerFirst);

  // The compute stream consumes the field outputs after the branch rejoins.
  const auto& terms = response.terms;
  for (const auto& output :
       {terms.atom_energy, response.derivative, terms.force, terms.atom_virial,
        terms.frame_virial}) {
    if (output.defined()) {
      output.record_stream(frame.stream);
    }
  }
  return response;
}

}  // namespace deepmd::long_range
