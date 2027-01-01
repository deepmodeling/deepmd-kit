# SPDX-License-Identifier: LGPL-3.0-or-later

string(REGEX REPLACE "^[0-9]+[.]" "" torch_cuda_minor "${torch_cuda}")
math(EXPR cudart_version
     "${torch_cuda_major} * 1000 + ${torch_cuda_minor} * 10")
set_property(
  SOURCE registration.cc
  APPEND
  PROPERTY COMPILE_DEFINITIONS "DEEPMD_TORCH_CUDART=${cudart_version}")
option(DEEPMD_ENABLE_DPA4_FP64 "Enable double precision DPA4 training kernels"
       OFF)
option(DEEPMD_ENABLE_DPA4_ALL_SHAPES "Build additional DPA4C shapes" OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckLinkerFlag)
  set(script "${CMAKE_CURRENT_SOURCE_DIR}/device/nv/dispatch/cuda_fatbin.ld")
  check_linker_flag(CXX "LINKER:-T,${script}" DEEPMD_HAS_FATBIN_SCRIPT)
  if(DEEPMD_HAS_FATBIN_SCRIPT)
    target_link_options(deepmd PRIVATE "LINKER:-T,${script}")
    set_property(
      TARGET deepmd
      APPEND
      PROPERTY LINK_DEPENDS "${script}")
  endif()
endif()
include(device/nv/dpa4/sources.cmake)
deepmd_dpa4_so2_sources(fwd)
include(device/nv/dpa4c/sources.cmake)
deepmd_dpa4_so2_sources(bwd)
deepmd_dpa4_sources()

target_sources(
  deepmd_torch
  PRIVATE device/nv/registration.cc
          device/nv/dpa4c/frames.cc
          device/nv/exchange/border_exchange.cu
          device/nv/fitting/graph_fitting.cu
          device/nv/math/linear/frozen_weights.cu
          device/nv/tabulation/points.cu
          device/nv/workspace/graph_workspace.cc)

target_sources(
  deepmd_torch
  PRIVATE device/nv/graph/canonical_pair.cu
          device/nv/graph/canonical_rows.cu
          device/nv/graph/contact_clamp.cu
          device/nv/graph/edge_force_virial.cu
          device/nv/graph/frame.cu
          device/nv/graph/exclusive_scan.cu
          device/nv/graph/nv_matrix.cu
          device/nv/graph/ragged_nv_graph.cu
          device/nv/graph/verlet.cu
          device/nv/graph/graph_session.cc
          device/nv/graph/species_tables.cc)

target_sources(
  deepmd_torch
  PRIVATE device/nv/long_range/readout/charge_readout.cc
          device/nv/long_range/direct/direct_sum.cu
          device/nv/long_range/domain_exchange.cc
          device/nv/long_range/latent_charge_sum.cu
          device/nv/long_range/mesh/mesh.cu
          device/nv/long_range/mesh/mesh_sum.cu
          device/nv/long_range/multipole.cc
          device/nv/long_range/direct/multipole_direct.cu
          device/nv/long_range/mesh/multipole_mesh.cu
          device/nv/long_range/readout/readout.cc)
set_property(
  SOURCE device/nv/long_range/direct/direct_sum.cu
  APPEND
  PROPERTY COMPILE_OPTIONS "--use_fast_math")
# Field derivatives are linked by training programs that consume them.
function(deepmd_multipole_training_sources)
  target_sources(
    deepmd_torch
    PRIVATE device/nv/long_range/train/constraint.cu
            device/nv/long_range/train/direct.cu
            device/nv/long_range/train/field.cc
            device/nv/long_range/train/mesh.cu
            device/nv/long_range/train/network.cc
            device/nv/long_range/train/network.cu
            device/nv/long_range/train/reciprocal.cu
            device/nv/long_range/train/sites.cu)
endfunction()

target_sources(
  deepmd_torch
  PRIVATE device/nv/train/graph/batch.cu device/nv/train/graph/pair_index.cu
          device/nv/train/readout/outputs.cu)

# Only backends with a registered model program need the traversal engine.
function(deepmd_training_sources)
  target_sources(
    deepmd_torch
    PRIVATE device/nv/train/graph/graph.cu
            device/nv/train/readout/electronic.cu
            device/nv/train/engine.cc
            device/nv/train/readout/fitting.cu
            device/nv/train/linear/linear.cu
            device/nv/train/linear/primitives.cu
            device/nv/train/program.cc
            device/nv/train/sweep.cu
            device/nv/train/linear/radial_mixed.cu
            device/nv/train/linear/radial_projection.cu
            device/nv/train/graph/scalar_pairs.cu)
endfunction()
