// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace torch {
class Library;
}

namespace deepmd {
void register_cuda_contact_record(torch::Library& cuda);
void register_cuda_graph(torch::Library& cuda);
void register_cuda_frame_sum(torch::Library& cuda);
void register_cuda_matrix(torch::Library& cuda);
void register_cuda_ragged_graph(torch::Library& cuda);
void register_cuda_verlet(torch::Library& cuda);
void register_cuda_edge_radial(torch::Library& definitions,
                               torch::Library& cuda);
void register_cuda_grid_pair(torch::Library& definitions, torch::Library& cuda);
void register_cuda_so2_conv(torch::Library& definitions, torch::Library& cuda);
void register_cuda_so2_training(torch::Library& definitions,
                                torch::Library& cuda,
                                torch::Library& autograd);
void register_cuda_wigner_dense(torch::Library& definitions,
                                torch::Library& cuda);
void register_cuda_wigner_runs(torch::Library& definitions,
                               torch::Library& cuda);
void register_cuda_zonal_scatter(torch::Library& definitions,
                                 torch::Library& cuda);
void register_cuda_fitting(torch::Library& definitions, torch::Library& cuda);
void register_cuda_charge_sum(torch::Library& cuda);
}  // namespace deepmd

namespace deepmd::long_range {
void register_cuda_multipole_sum(torch::Library& cuda);
void register_cuda_domain_exchange(torch::Library& definitions);
}  // namespace deepmd::long_range

namespace deepmd_dpa4c {
void register_cuda_dpa4c(torch::Library& definitions, torch::Library& cuda);
void register_cuda_frames(torch::Library& cuda);
}  // namespace deepmd_dpa4c

namespace deepmd::training {
void register_cuda_batch(torch::Library& training);
void register_cuda_pair_index(torch::Library& training);
void register_cuda_outputs(torch::Library& training);
}  // namespace deepmd::training

namespace deepmd::runtime {
void register_cuda_graph_session(torch::Library& definitions);
}  // namespace deepmd::runtime
