deepmd_add_api_test(
  runUnitTests_c
  runUnitTests_c
  [["deepmd.hpp"]]
  SHARED_SOURCES
  test_deepmd_exception.cc
  test_read_file_to_string.cc
  test_select_by_type.cc
  test_select_map.cc)
target_link_libraries(runUnitTests_c PRIVATE ${LIB_DEEPMD_C})
target_include_directories(runUnitTests_c PRIVATE ../src)
