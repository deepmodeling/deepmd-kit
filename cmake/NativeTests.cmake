if(NOT TARGET GTest::gtest_main)
  find_package(GTest QUIET)
endif()
if(NOT TARGET GTest::gtest_main)
  include(FetchContent)
  block()
  if(USE_GITEE_GTEST)
    set(repository "https://gitee.com/mirrors/googletest.git")
  else()
    set(repository "https://github.com/google/googletest.git")
  endif()
  set(BUILD_SHARED_LIBS OFF)
  set(BUILD_GMOCK OFF)
  set(INSTALL_GTEST OFF)
  set(gtest_force_shared_crt ON)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY "${repository}"
    GIT_TAG v1.14.0
    GIT_SHALLOW TRUE
    UPDATE_DISCONNECTED TRUE)
  FetchContent_MakeAvailable(googletest)
  target_compile_definitions(gtest PUBLIC _GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI})
  endblock()
endif()

function(deepmd_add_native_test target)
  cmake_parse_arguments(PARSE_ARGV 1 test "DIRECTORY" "" "DEFAULTS;SOURCES")
  if(test_UNPARSED_ARGUMENTS
     OR test_KEYWORDS_MISSING_VALUES
     OR (test_DIRECTORY AND test_SOURCES))
    message(
      FATAL_ERROR "${target} expects DIRECTORY or SOURCES with a file list")
  endif()
  if(test_DIRECTORY)
    file(GLOB_RECURSE test_SOURCES CONFIGURE_DEPENDS test_*.cc)
  endif()
  if(NOT test_SOURCES)
    message(FATAL_ERROR "No test sources selected for ${target}")
  endif()
  add_executable(${target} ${test_SOURCES})
  target_include_directories(${target}
                             PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpp/support")
  deepmd_target_defaults(${target} ${test_DEFAULTS})
  target_link_libraries(${target} PRIVATE GTest::gtest_main)
  add_test(NAME ${target} COMMAND ${target})

  # A caller may have another SDK on the library search path. Resolve the
  # libraries of the tested targets first, including the runtime loaded by name.
  if(APPLE)
    set(loader_path DYLD_LIBRARY_PATH)
  elseif(WIN32)
    set(loader_path PATH)
  else()
    set(loader_path LD_LIBRARY_PATH)
  endif()
  get_property(runtime_targets GLOBAL PROPERTY DEEPMD_RUNTIME_TARGETS)
  foreach(library IN LISTS runtime_targets)
    set_property(
      TEST ${target}
      APPEND
      PROPERTY ENVIRONMENT_MODIFICATION
               "${loader_path}=path_list_prepend:$<TARGET_FILE_DIR:${library}>")
  endforeach()
endfunction()

function(deepmd_add_api_test target)
  cmake_parse_arguments(PARSE_ARGV 1 test "" "" "HEADERS;SHARED_SOURCES")
  if(test_UNPARSED_ARGUMENTS OR test_KEYWORDS_MISSING_VALUES)
    message(
      FATAL_ERROR "${target} expects named HEADERS and SHARED_SOURCES lists")
  endif()
  if(TARGET deepmd_runtime)
    # The tests instantiate graph assembly and communicator helpers inline.
    deepmd_add_native_test(${target} DIRECTORY DEFAULTS OPENMP MPI)
  else()
    if(NOT test_SHARED_SOURCES)
      message(
        FATAL_ERROR
          "${target} requires SHARED_SOURCES without the model runtime")
    endif()
    deepmd_add_native_test(${target} SOURCES ${test_SHARED_SOURCES})
  endif()
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_link_libraries(${target} PRIVATE ${LIB_DEEPMD_CC})
  target_precompile_headers(${target} PRIVATE [["test_utils.h"]]
                            ${test_HEADERS})

  if(TARGET deepmd_runtime)
    add_dependencies(${target} deepmd_runtime deepmd_op_pt)
    target_compile_definitions(
      ${target} PRIVATE BUILD_PYTORCH DP_TEST_CASES="${test_cases}"
                        DP_TEST_MODELS="${DEEPMD_TEST_MODEL_DIR}")
    target_include_directories(${target}
                               PRIVATE "${DEEPMD_CPP_SOURCE_DIR}/runtime")
    target_link_libraries(${target} PRIVATE deepmd_json ${TORCH_LIBRARIES})
    set_tests_properties(
      ${target}
      PROPERTIES FIXTURES_REQUIRED ${target}_models ENVIRONMENT
                 "DP_BACKEND_PLUGIN_PATH=$<TARGET_FILE_DIR:deepmd_runtime>")
  endif()
endfunction()
