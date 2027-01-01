add_executable(test_mesh_size test_mesh_size.cc)
target_compile_features(test_mesh_size PRIVATE cxx_std_17)
target_include_directories(test_mesh_size
                           PRIVATE "${PROJECT_SOURCE_DIR}/src/cpp")
add_test(NAME runtime.mesh_size COMMAND test_mesh_size)

if(TARGET native_test)
  add_executable(test_replay test_replay.cc)
  target_link_libraries(test_replay PRIVATE native_test)
  add_test(NAME runtime.replay COMMAND test_replay)
  set_tests_properties(runtime.replay PROPERTIES SKIP_RETURN_CODE 77)
endif()
