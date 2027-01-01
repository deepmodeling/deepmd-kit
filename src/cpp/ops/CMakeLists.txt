# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd PRIVATE workspace/local_node_extent.cc)
target_include_directories(deepmd PRIVATE .)

add_library(
  deepmd_torch OBJECT
  registration.cc
  dpa4c/ops.cc
  exchange/border_exchange.cc
  exchange/border_plan.cc
  fitting/ops.cc
  graph/ops.cc
  long_range/ops.cc
  tabulation/ops.cc)
target_include_directories(deepmd_torch PRIVATE .)

include(device/cpu/sources.cmake)
if(DEEPMD_NATIVE STREQUAL "nv")
  include(device/nv/sources.cmake)
endif()
