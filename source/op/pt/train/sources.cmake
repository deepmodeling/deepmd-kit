# SPDX-License-Identifier: LGPL-3.0-or-later

if(DEEPMD_PT_CUDA)
  target_sources(deepmd_op_pt PRIVATE train/batch.cu train/graph.cu
                                      train/pair_index.cu)
endif()

# Only backends with a registered model program need the traversal engine.
function(deepmd_training_sources)
  target_sources(
    deepmd_op_pt
    PRIVATE train/electronic.cu
            train/engine.cc
            train/fitting.cu
            train/linear.cu
            train/primitives.cu
            train/program.cc
            train/radial_mixed.cu
            train/radial_projection.cu
            train/scalar_pairs.cu)
endfunction()
