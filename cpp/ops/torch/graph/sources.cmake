# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(
  deepmd_op_pt PRIVATE graph/ops.cc graph/cpu/edge_force_virial.cc
                       graph/cpu/neighbor_search.cc graph/cpu/nv_matrix.cc)
if(DEEPMD_PT_CUDA)
  target_sources(
    deepmd_op_pt
    PRIVATE graph/gpu/nv/canonical_pair.cu
            graph/gpu/nv/canonical_rows.cu
            graph/gpu/nv/contact_clamp.cu
            graph/gpu/nv/edge_force_virial.cu
            graph/gpu/nv/ragged_nv_graph.cu
            graph/gpu/nv/graph_session.cc
            graph/gpu/nv/species_tables.cc)
  set_property(
    SOURCE graph/gpu/nv/ragged_nv_graph.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--expt-relaxed-constexpr")
endif()
