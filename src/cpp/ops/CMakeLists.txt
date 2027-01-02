# SPDX-License-Identifier: LGPL-3.0-or-later

target_include_directories(deepmd PRIVATE .)

include(cmake/sources.cmake)
target_include_directories(deepmd_torch PRIVATE .)

include(device/cpu/cmake/sources.cmake)
if(DEEPMD_NATIVE STREQUAL "nv")
  include(device/nv/cmake/sources.cmake)
endif()
