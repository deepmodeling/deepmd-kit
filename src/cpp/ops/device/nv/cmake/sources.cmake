# SPDX-License-Identifier: LGPL-3.0-or-later

string(REGEX REPLACE "^[0-9]+[.]" "" torch_cuda_minor "${torch_cuda}")
math(EXPR cudart_version
     "${torch_cuda_major} * 1000 + ${torch_cuda_minor} * 10")
set_property(
  SOURCE registration/operators.cc TARGET_DIRECTORY deepmd_torch
  APPEND
  PROPERTY COMPILE_DEFINITIONS "DEEPMD_TORCH_CUDART=${cudart_version}")
option(DEEPMD_ENABLE_DPA4_FP64 "Enable double precision DPA4 training kernels"
       OFF)
option(DEEPMD_ENABLE_DPA4_ALL_SHAPES "Build additional DPA4C shapes" OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckLinkerFlag)
  set(script "${CMAKE_CURRENT_SOURCE_DIR}/device/nv/cmake/cuda_fatbin.ld")
  check_linker_flag(CXX "LINKER:-T,${script}" DEEPMD_HAS_FATBIN_SCRIPT)
  if(DEEPMD_HAS_FATBIN_SCRIPT)
    target_link_options(deepmd PRIVATE "LINKER:-T,${script}")
    set_property(
      TARGET deepmd
      APPEND
      PROPERTY LINK_DEPENDS "${script}")
  endif()
endif()
include(device/nv/cmake/dpa4.cmake)
deepmd_dpa4_so2_sources(fwd)
include(device/nv/cmake/dpa4c.cmake)
deepmd_dpa4_so2_sources(bwd)
deepmd_dpa4_sources()

target_sources(
  deepmd_torch
  PRIVATE device/nv/registration/operators.cc
          device/nv/dpa4c/frames/evaluate.cc
          device/nv/exchange/border_exchange.cu
          device/nv/fitting/graph_fitting.cu
          device/nv/deviation/compare.cu
          device/nv/tabulation/points.cu)

target_sources(
  deepmd_torch
  PRIVATE device/nv/graph/observables/pair_energy.cu
          device/nv/graph/contact/contact_record.cu
          device/nv/graph/observables/edge_force_virial.cu
          device/nv/graph/frames/frame.cu
          device/nv/graph/indexing/exclusive_scan.cu
          device/nv/graph/indexing/csr.cu
          device/nv/graph/neighbors/candidates.cu
          device/nv/graph/neighbors/neighbor_matrix.cu
          device/nv/graph/neighbors/neighbor_search.cu)

target_sources(
  deepmd_torch
  PRIVATE device/nv/long_range/readout/charge_readout.cc
          device/nv/long_range/direct/charge.cu
          device/nv/long_range/charge/latent_charge_sum.cu
          device/nv/long_range/mesh/plans.cu
          device/nv/long_range/mesh/charge.cu
          device/nv/long_range/multipole/field.cc
          device/nv/long_range/direct/multipole.cu
          device/nv/long_range/mesh/multipole.cu)
set_property(
  SOURCE device/nv/long_range/direct/charge.cu TARGET_DIRECTORY deepmd_torch
  APPEND
  PROPERTY COMPILE_OPTIONS "--use_fast_math")
target_sources(
  deepmd_torch
  PRIVATE device/nv/train/graph/batch.cu device/nv/train/graph/pair_index.cu
          device/nv/train/readout/outputs.cu)

include(device/nv/cmake/training.cmake)
