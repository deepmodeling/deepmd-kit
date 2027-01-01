// SPDX-License-Identifier: LGPL-3.0-or-later
#include "registration.h"

#include "ops/registration.h"

namespace deepmd {

void register_cuda_operators(torch::Library& definitions,
                             torch::Library& cuda,
                             torch::Library& autograd,
                             torch::Library& training) {
  register_cuda_contact_record(cuda);
  register_cuda_graph(cuda);
  register_cuda_frame_sum(cuda);
  register_cuda_matrix(cuda);
  register_cuda_ragged_graph(cuda);
  register_cuda_verlet(cuda);
  register_cuda_edge_radial(definitions, cuda);
  register_cuda_grid_pair(definitions, cuda);
  register_cuda_so2_conv(definitions, cuda);
  register_cuda_so2_training(definitions, cuda, autograd);
  register_cuda_wigner_dense(definitions, cuda);
  register_cuda_wigner_runs(definitions, cuda);
  register_cuda_zonal_scatter(definitions, cuda);
  register_cuda_fitting(definitions, cuda);
  register_cuda_charge_sum(cuda);
  long_range::register_cuda_multipole_sum(cuda);
  long_range::register_cuda_domain_exchange(definitions);
  deepmd_dpa4c::register_cuda_dpa4c(definitions, cuda);
  deepmd_dpa4c::register_cuda_frames(cuda);
  training::register_cuda_batch(training);
  training::register_cuda_pair_index(training);
  training::register_cuda_outputs(training);
  // TorchBind classes are process-wide. Install the class only after all
  // operator schemas and kernels have been accepted by the dispatcher.
  runtime::register_cuda_graph_session(definitions);
}

}  // namespace deepmd
