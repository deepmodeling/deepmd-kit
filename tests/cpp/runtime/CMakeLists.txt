add_executable(test_mesh_size test_mesh_size.cc)
target_compile_features(test_mesh_size PRIVATE cxx_std_17)
target_include_directories(test_mesh_size
                           PRIVATE "${PROJECT_SOURCE_DIR}/src/cpp")
add_test(NAME runtime.mesh_size COMMAND test_mesh_size)

add_executable(test_device test_device.cc)
target_compile_features(test_device PRIVATE cxx_std_${torch_standard})
target_include_directories(
  test_device PRIVATE "${PROJECT_SOURCE_DIR}/src/cpp"
                      "${PROJECT_SOURCE_DIR}/src/cpp/include")
target_link_libraries(test_device PRIVATE ${TORCH_LIBRARIES})
add_test(NAME runtime.device COMMAND test_device)

if(TARGET native_test)
  target_compile_definitions(test_device PRIVATE DEEPMD_TORCH_HAS_CUDA)
  target_link_libraries(test_device PRIVATE CUDA::cudart)
  set_tests_properties(runtime.device PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(test_replay test_replay.cc)
  target_link_libraries(test_replay PRIVATE native_test)
  add_test(NAME runtime.replay COMMAND test_replay)
  set_tests_properties(runtime.replay PROPERTIES SKIP_RETURN_CODE 77)
endif()
