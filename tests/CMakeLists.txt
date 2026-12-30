# The SDK and host clients share generated deployment models. Reference inputs
# remain read-only in tests/cases.
set(model_dir "$ENV{DEEPMD_TEST_MODEL_DIR}")
if(NOT model_dir)
  set(model_dir "${CMAKE_CURRENT_BINARY_DIR}/models")
endif()
set(DEEPMD_TEST_MODEL_DIR
    "${model_dir}"
    CACHE PATH "Directory for native test models and their reference outputs")

cmake_path(ABSOLUTE_PATH DEEPMD_TEST_MODEL_DIR BASE_DIRECTORY
           "${PROJECT_BINARY_DIR}" NORMALIZE)
set(test_cases "${CMAKE_CURRENT_SOURCE_DIR}/cases")

if(TARGET deepmd_runtime)
  add_subdirectory(cases/deployment)
endif()
if(BUILD_CPP_IF AND NOT DEEPMD_C_ROOT)
  include(NativeTests)
  add_subdirectory(cpp/lib)
  add_subdirectory(cpp/api_cc)
  add_subdirectory(cpp/api_c)
endif()
if(TARGET dp_ipi)
  add_subdirectory(integration/ipi)
endif()
if(TARGET deepmd_nodejs)
  add_subdirectory(integration/nodejs)
endif()
