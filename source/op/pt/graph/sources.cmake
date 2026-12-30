# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(
  deepmd_op_pt PRIVATE graph/ops.cc graph/edge_force_virial_cpu.cc
                       graph/neighbor_search_cpu.cc graph/nv_matrix_cpu.cc)
if(DEEPMD_PT_CUDA)
  target_sources(
    deepmd_op_pt
    PRIVATE graph/canonical_pair.cu graph/canonical_rows.cu
            graph/contact_clamp.cu graph/edge_force_virial.cu
            graph/ragged_nv_graph.cu)
  set_property(
    SOURCE graph/ragged_nv_graph.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--expt-relaxed-constexpr")
endif()
