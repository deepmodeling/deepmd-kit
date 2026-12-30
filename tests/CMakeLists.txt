# The SDK and host clients share generated deployment models. Reference inputs
# remain read-only in tests/cases.
set(cxx_flags "${CMAKE_CXX_FLAGS}")
if(CMAKE_BUILD_TYPE)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type)
  string(APPEND cxx_flags " ${CMAKE_CXX_FLAGS_${build_type}}")
endif()
set(DEEPMD_TEST_LSAN FALSE)
if(cxx_flags MATCHES "(^|[ \t])-fsanitize=[^ \t]*leak")
  set(DEEPMD_TEST_LSAN TRUE)
endif()

set(DEEPMD_TEST_MODEL_DIR
    "$ENV{DEEPMD_TEST_MODEL_DIR}"
    CACHE
      PATH
      "Directory for native test models and their reference outputs (empty uses a build-tree default)"
)
if(NOT DEEPMD_TEST_MODEL_DIR)
  # LeakSanitizer fixtures use serial codegen and omit incompatible graphs.
  if(DEEPMD_TEST_LSAN)
    set(DEEPMD_TEST_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/models-lsan")
  else()
    set(DEEPMD_TEST_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/models")
  endif()
endif()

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
