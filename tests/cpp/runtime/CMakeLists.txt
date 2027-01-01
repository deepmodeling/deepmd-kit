add_executable(test_replay test_replay.cc)
target_link_libraries(test_replay PRIVATE native_test)
add_test(NAME runtime.replay COMMAND test_replay)
set_tests_properties(runtime.replay PROPERTIES SKIP_RETURN_CODE 77)
