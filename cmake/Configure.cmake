# SPDX-License-Identifier: LGPL-3.0-or-later

set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS VERSION)

set(DEEPMD_NATIVE
    cpu
    CACHE STRING "Native implementations to build (cpu or nv)")
set_property(CACHE DEEPMD_NATIVE PROPERTY STRINGS cpu nv)
if(NOT DEEPMD_NATIVE MATCHES "^(cpu|nv)$")
  message(
    FATAL_ERROR "Expected DEEPMD_NATIVE=cpu or nv, got '${DEEPMD_NATIVE}'.")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(cmake/Torch.cmake)
find_package(OpenMP QUIET COMPONENTS CXX)
