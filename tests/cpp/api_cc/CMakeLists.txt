deepmd_add_api_test(
  runUnitTests_cc
  SHARED_SOURCES
  test_deepmd_exception.cc
  test_ewald.cc
  test_neighbor_list_data.cc
  test_pair_exclude_table.cc
  test_read_file_to_string.cc
  test_select_map.cc
  test_select_real_atoms.cc
  test_select_real_atoms_sendlist.cc)

if(TARGET deepmd_runtime)
  target_compile_definitions(
    runUnitTests_cc PRIVATE $<$<BOOL:${DEEPMD_TEST_LSAN}>:DP_TEST_LSAN>
                            $<$<BOOL:${DEEPMD_TEST_MESH}>:DP_TEST_MESH>)
  target_include_directories(runUnitTests_cc
                             PRIVATE "${PROJECT_SOURCE_DIR}/cpp/ops/torch")
endif()
