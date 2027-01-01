// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

namespace torch {
class Library;
}

namespace deepmd {

/// Claim the operator namespaces and register the selected implementations.
void register_operators();
void configure_cpu_allocator();

void define_graph(torch::Library& definitions);
void define_fitting(torch::Library& definitions);
void define_dpa4c(torch::Library& definitions);
void define_long_range(torch::Library& definitions);
void define_exchange(torch::Library& definitions);
void define_host_exchange(torch::Library& definitions);
void register_tabulation(torch::Library& definitions);
void register_cpu_graph(torch::Library& definitions);
void register_cpu_fitting(torch::Library& definitions);
void register_cpu_dpa4c(torch::Library& definitions);
void register_cpu_neighbors(torch::Library& cpu);
void register_cpu_frames(torch::Library& cpu);
void register_cpu_matrix(torch::Library& cpu);
void register_cpu_transport(torch::Library& cpu);
void register_host_exchange(torch::Library& kernels);
void register_exchange(torch::Library& kernels);
void register_graph_autograd(torch::Library& autograd);
void register_long_range_autograd(torch::Library& autograd);

#ifdef DEEPMD_TORCH_HAS_CUDA
void register_cuda_operators(torch::Library& definitions,
                             torch::Library& cuda,
                             torch::Library& autograd,
                             torch::Library& training);
#endif

}  // namespace deepmd
