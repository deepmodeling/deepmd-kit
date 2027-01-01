cmake_minimum_required(VERSION 3.25.2)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(DeePMDClients LANGUAGES C CXX)
  include(cmake/sdk.cmake)
  enable_testing()
endif()

include(cmake/clients.cmake)

# Private kernels require the build tree. SDK clients use only DeePMD::c.
if(TARGET deepmd_torch AND DEEPMD_NATIVE STREQUAL "nv")
  set(native_root "${PROJECT_SOURCE_DIR}/src/cpp")
  include("${native_root}/ops/device/nv/cmake/training.cmake")
  add_library(native_test INTERFACE)
  target_compile_features(native_test INTERFACE cxx_std_${torch_standard})
  target_include_directories(
    native_test INTERFACE "${native_root}" "${native_root}/include"
                          "${native_root}/ops")
  target_link_libraries(native_test INTERFACE ${TORCH_LIBRARIES} CUDA::cudart)
  add_subdirectory(training)
endif()
if(TARGET deepmd_torch)
  add_subdirectory(runtime)
endif()
