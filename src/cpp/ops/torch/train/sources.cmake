# SPDX-License-Identifier: LGPL-3.0-or-later

if(DEEPMD_PT_CUDA)
  target_sources(
    deepmd_op_pt
    PRIVATE train/gpu/nv/graph/batch.cu train/gpu/nv/graph/pair_index.cu
            train/gpu/nv/readout/outputs.cu)
endif()

# Only backends with a registered model program need the traversal engine.
function(deepmd_training_sources)
  target_sources(
    deepmd_op_pt
    PRIVATE train/gpu/nv/graph/graph.cu
            train/gpu/nv/readout/electronic.cu
            train/gpu/nv/engine.cc
            train/gpu/nv/readout/fitting.cu
            train/gpu/nv/linear/linear.cu
            train/gpu/nv/linear/primitives.cu
            train/gpu/nv/program.cc
            train/gpu/nv/sweep.cu
            train/gpu/nv/linear/radial_mixed.cu
            train/gpu/nv/linear/radial_projection.cu
            train/gpu/nv/graph/scalar_pairs.cu)
endfunction()
