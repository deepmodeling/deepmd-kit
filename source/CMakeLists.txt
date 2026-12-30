cmake_minimum_required(VERSION 3.25.2)
project(DeePMD LANGUAGES NONE)
list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

include(Options)
include(Install)

# A Python installation without extensions needs only the package metadata.
set(DP_VARIANT cpu)
if(BUILD_CPP_IF OR ENABLE_PYTORCH)
  enable_language(C CXX)
  include(Toolchain)
  if(ENABLE_PYTORCH)
    include(PyTorch)
  elseif(NOT DEFINED OP_CXX_ABI)
    set(OP_CXX_ABI 1)
  endif()
endif()
include(Version)
if(BUILD_PY_IF)
  add_subdirectory(config)
endif()
if(NOT BUILD_CPP_IF AND NOT ENABLE_PYTORCH)
  return()
endif()

set(LIB_DEEPMD deepmd)
set(LIB_DEEPMD_CC deepmd_cc)
set(LIB_DEEPMD_C deepmd_c)
set(LIB_DEEPMD_IPI deepmd_ipi)
set(DEEPMD_C_HEADERS
    "${PROJECT_SOURCE_DIR}/api_c/include/c_api.h"
    "${PROJECT_SOURCE_DIR}/api_c/include/deepmd.hpp"
    "${PROJECT_SOURCE_DIR}/api_c/include/tensor.h"
    "${PROJECT_SOURCE_DIR}/api_c/include/canonical_graph.h")

if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(cmake/coverage_config)
  if(BUILD_CPP_IF AND NOT DEEPMD_C_ROOT)
    include(NativeTests)
  endif()
endif()

if(DEEPMD_C_ROOT)
  include(ImportC)
else()
  add_subdirectory(lib)
  if(ENABLE_PYTORCH)
    add_subdirectory(op/pt)
  endif()
  if(BUILD_CPP_IF)
    add_subdirectory(api_cc)
    add_subdirectory(api_c)
  endif()
endif()

if(BUILD_CPP_IF)
  add_subdirectory(lmp)
  if(ENABLE_IPI OR DEEPMD_INSTALL_SDK)
    add_subdirectory(ipi)
  endif()
  if(BUILD_NODEJS_IF)
    add_subdirectory(nodejs)
  endif()
endif()
if(DEEPMD_INSTALL_SDK OR PACKAGE_C)
  include(Export)
endif()

configure_file(cmake/cmake_uninstall.cmake.in cmake_uninstall.cmake @ONLY)
add_custom_target(
  uninstall COMMAND "${CMAKE_COMMAND}" -P
                    "${PROJECT_BINARY_DIR}/cmake_uninstall.cmake")
