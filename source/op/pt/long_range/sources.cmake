# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd_op_pt PRIVATE long_range/ops.cc)
if(DEEPMD_PT_CUDA)
  target_sources(
    deepmd_op_pt
    PRIVATE long_range/charge_readout.cc
            long_range/direct_sum.cu
            long_range/domain_exchange.cc
            long_range/latent_charge_sum.cu
            long_range/mesh.cu
            long_range/mesh_sum.cu
            long_range/multipole.cc
            long_range/multipole_direct.cu
            long_range/multipole_mesh.cu
            long_range/readout.cc)
  set_property(
    SOURCE long_range/direct_sum.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
endif()
# Field derivatives are linked by training programs that consume them.
function(deepmd_multipole_training_sources)
  target_sources(
    deepmd_op_pt
    PRIVATE long_range/train/constraint.cu
            long_range/train/direct.cu
            long_range/train/field.cc
            long_range/train/mesh.cu
            long_range/train/network.cc
            long_range/train/network.cu
            long_range/train/reciprocal.cu
            long_range/train/sites.cu)
endfunction()
