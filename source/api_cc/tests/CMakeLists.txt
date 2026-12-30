deepmd_add_api_test(
  runUnitTests_cc
  runUnitTest_cc
  SHARED_SOURCES
  test_deepmd_exception.cc
  test_ewald.cc
  test_neighbor_list_data.cc
  test_pair_exclude_table.cc
  test_read_file_to_string.cc
  test_select_by_type.cc
  test_select_map.cc
  test_select_real_atoms.cc
  test_select_real_atoms_sendlist.cc)

if(TARGET deepmd_runtime)
  target_include_directories(runUnitTests_cc PRIVATE ../src/runtime
                                                     ../../op/pt/runtime)
endif()
