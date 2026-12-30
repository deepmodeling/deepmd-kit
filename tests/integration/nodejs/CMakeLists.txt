find_program(NODE_EXECUTABLE node REQUIRED)
add_test(
  NAME test_nodejs
  COMMAND
    "${NODE_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_deeppot.js"
    "${DEEPMD_TEST_MODEL_DIR}/deeppot_sea.pt2"
    "$<TARGET_PROPERTY:deepmd_nodejs,BINARY_DIR>/package")
if(TARGET deepmd_test_model_sea)
  set_tests_properties(test_nodejs PROPERTIES FIXTURES_REQUIRED
                                              deepmd_test_model_sea)
endif()
