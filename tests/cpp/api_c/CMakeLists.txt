deepmd_add_api_test(
  runUnitTests_c
  HEADERS
  [["deepmd.hpp"]]
  SHARED_SOURCES
  inputs/test_deepmd_exception.cc
  inputs/test_read_file_to_string.cc
  inputs/test_select_map.cc)
target_link_libraries(runUnitTests_c PRIVATE ${LIB_DEEPMD_C})
