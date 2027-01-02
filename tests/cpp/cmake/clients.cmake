# SPDX-License-Identifier: LGPL-3.0-or-later

add_executable(test_program api/test_program.cc)
target_compile_features(test_program PRIVATE cxx_std_17)
target_link_libraries(test_program PRIVATE DeePMD::c)
if(TARGET deepmd_torch)
  add_test(NAME api.program COMMAND test_program)
else()
  file(READ "${DeePMD_DIR}/../../../share/deepmd/native.json" record)
  string(JSON build_id GET "${record}" build_id)
  add_test(NAME api.program COMMAND test_program "${build_id}")
endif()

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
  foreach(case IN ITEMS frames density tensors spin conditions exclusions)
    add_executable(test_${case} api/test_${case}.cc)
    target_compile_features(test_${case} PRIVATE cxx_std_17)
    target_link_libraries(test_${case} PRIVATE DeePMD::c)
    add_test(NAME api.${case} COMMAND test_${case} "${DEEPMD_TEST_PROGRAMS}")
  endforeach()
endif()
