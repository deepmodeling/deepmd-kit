# SPDX-License-Identifier: LGPL-3.0-or-later

# Field derivatives are linked by training programs that consume them.
function(deepmd_multipole_training_sources target)
  target_sources(
    ${target}
    PRIVATE
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/sources/constraint.cu
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/electrostatics/direct.cu
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/electrostatics/field.cc
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/electrostatics/mesh.cu
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/sources/network.cc
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/sources/network.cu
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/electrostatics/reciprocal.cu
      ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../long_range/train/sources/sites.cu)
endfunction()

# Only backends with a registered model program need the traversal engine.
function(deepmd_training_sources target)
  target_sources(
    ${target}
    PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/graph/csr.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/readout/electronic.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/traversal/engine.cc
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/readout/fitting.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/linear/projection.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/linear/pointwise.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/linear/indexing.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/traversal/program.cc
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/traversal/sweep.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/radial/mixed.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/radial/projection.cu
            ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../train/radial/scalar_pairs.cu)
endfunction()
