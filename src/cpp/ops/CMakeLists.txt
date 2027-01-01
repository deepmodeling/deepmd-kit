# SPDX-License-Identifier: LGPL-3.0-or-later

target_include_directories(deepmd PRIVATE .)

target_sources(
  deepmd_torch
  PRIVATE registration/operators.cc
          dpa4c/ops.cc
          exchange/border_exchange.cc
          exchange/border_plan.cc
          fitting/ops.cc
          graph/ops.cc
          long_range/ops.cc
          tabulation/ops.cc)
target_include_directories(deepmd_torch PRIVATE .)

include(device/cpu/cmake/sources.cmake)
if(DEEPMD_NATIVE STREQUAL "nv")
  include(device/nv/cmake/sources.cmake)
endif()
