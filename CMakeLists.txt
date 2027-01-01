cmake_minimum_required(VERSION 3.25.2)
file(STRINGS VERSION release LIMIT_COUNT 1)
string(REGEX MATCH "^[0-9]+[.][0-9]+[.][0-9]+" version "${release}")
project(
  DeePMD
  VERSION "${version}"
  LANGUAGES CXX)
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
add_subdirectory(src/cpp)
include(cmake/Install.cmake)

option(BUILD_TESTING "Build native tests from the source checkout" OFF)
if(BUILD_TESTING)
  enable_language(C)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
