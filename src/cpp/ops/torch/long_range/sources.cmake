# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd_op_pt PRIVATE long_range/ops.cc)
if(DEEPMD_PT_CUDA)
  target_sources(
    deepmd_op_pt
    PRIVATE long_range/gpu/nv/readout/charge_readout.cc
            long_range/gpu/nv/direct/direct_sum.cu
            long_range/gpu/nv/domain_exchange.cc
            long_range/gpu/nv/latent_charge_sum.cu
            long_range/gpu/nv/mesh/mesh.cu
            long_range/gpu/nv/mesh/mesh_sum.cu
            long_range/gpu/nv/multipole.cc
            long_range/gpu/nv/direct/multipole_direct.cu
            long_range/gpu/nv/mesh/multipole_mesh.cu
            long_range/gpu/nv/readout/readout.cc)
  set_property(
    SOURCE long_range/gpu/nv/direct/direct_sum.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
endif()
# Field derivatives are linked by training programs that consume them.
function(deepmd_multipole_training_sources)
  target_sources(
    deepmd_op_pt
    PRIVATE long_range/gpu/nv/train/constraint.cu
            long_range/gpu/nv/train/direct.cu
            long_range/gpu/nv/train/field.cc
            long_range/gpu/nv/train/mesh.cu
            long_range/gpu/nv/train/network.cc
            long_range/gpu/nv/train/network.cu
            long_range/gpu/nv/train/reciprocal.cu
            long_range/gpu/nv/train/sites.cu)
endfunction()
