deepmd_add_api_test(
  runUnitTests_cc
  SHARED_SOURCES
  inputs/test_neighbor_list_data.cc
  inputs/test_pair_exclude_table.cc
  inputs/test_select_map.cc
  inputs/test_select_real_atoms.cc
  inputs/test_select_real_atoms_sendlist.cc
  loading/test_deepmd_exception.cc
  loading/test_read_file_to_string.cc
  outputs/test_ewald.cc)

if(TARGET deepmd_runtime)
  target_compile_definitions(
    runUnitTests_cc PRIVATE $<$<BOOL:${DEEPMD_TEST_LSAN}>:DP_TEST_LSAN>
                            $<$<BOOL:${DEEPMD_TEST_MESH}>:DP_TEST_MESH>)
  target_include_directories(runUnitTests_cc
                             PRIVATE "${DEEPMD_CPP_SOURCE_DIR}/ops/torch")
endif()
