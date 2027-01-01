cmake_minimum_required(VERSION 3.25.2)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(DeePMDClients LANGUAGES C CXX)
  find_package(DeePMD CONFIG REQUIRED)
  if(DEEPMD_NATIVE STREQUAL "nv")
    find_package(CUDAToolkit REQUIRED)
  endif()
  enable_testing()
endif()

add_executable(test_program api/test_program.cc)
target_compile_features(test_program PRIVATE cxx_std_17)
target_link_libraries(test_program PRIVATE DeePMD::c)
add_test(NAME api.program COMMAND test_program)

add_executable(test_deviation api/test_deviation.c)
target_compile_features(test_deviation PRIVATE c_std_99)
target_link_libraries(test_deviation PRIVATE DeePMD::c)
add_test(NAME api.deviation COMMAND test_deviation)

if(DEEPMD_NATIVE STREQUAL "nv")
  add_executable(test_deviation_cuda api/test_deviation_cuda.cc)
  target_compile_features(test_deviation_cuda PRIVATE cxx_std_17)
  target_link_libraries(test_deviation_cuda PRIVATE DeePMD::c CUDA::cudart)
  add_test(NAME api.deviation_cuda COMMAND test_deviation_cuda)
  set_tests_properties(api.deviation_cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()

set(DEEPMD_TEST_PROGRAMS
    ""
    CACHE PATH "Directory of frozen CPU test programs and references")
if(DEEPMD_TEST_PROGRAMS)
  foreach(case IN ITEMS frames tensors spin conditions exclusions)
    add_executable(test_${case} api/test_${case}.cc)
    target_compile_features(test_${case} PRIVATE cxx_std_17)
    target_link_libraries(test_${case} PRIVATE DeePMD::c)
    add_test(NAME api.${case} COMMAND test_${case} "${DEEPMD_TEST_PROGRAMS}")
  endforeach()
endif()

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
  add_subdirectory(runtime)
  add_subdirectory(training)
endif()
