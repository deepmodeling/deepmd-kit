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
  # The test executables embed GoogleTest without installing it in the SDK.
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

function(deepmd_add_native_test target test_name)
  cmake_parse_arguments(PARSE_ARGV 2 test "" "" "DEFAULTS")
  add_executable(${target} ${test_UNPARSED_ARGUMENTS})
  deepmd_target_defaults(${target} ${test_DEFAULTS})
  target_link_libraries(${target} PRIVATE GTest::gtest_main)
  add_test(NAME ${test_name} COMMAND ${target})

  if(DEEPMD_INSTALL_SDK)
    if(APPLE)
      set(origin "@loader_path")
    else()
      set(origin "$ORIGIN")
    endif()
    deepmd_set_client_rpath(${target} "${origin}/../lib")
    install(
      TARGETS ${target}
      DESTINATION bin
      ${DEEPMD_SDK_COMPONENT})
  endif()
endfunction()

function(deepmd_add_api_test target test_name)
  file(GLOB test_sources CONFIGURE_DEPENDS test_*.cc)
  if(TARGET deepmd_backend_pt)
    # The tests instantiate graph assembly and communicator helpers inline.
    set(api_defaults OPENMP MPI)
  endif()
  deepmd_add_native_test(${target} ${test_name} ${test_sources} DEFAULTS
                         ${api_defaults})
  set_tests_properties(${test_name} PROPERTIES WORKING_DIRECTORY
                                               "${CMAKE_CURRENT_SOURCE_DIR}")

  # Both interfaces use the same reference data and typed canonical cases.
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_include_directories(
    ${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/infer")
  target_link_libraries(${target} PRIVATE ${LIB_DEEPMD_CC})
  target_precompile_headers(${target} PRIVATE [["test_utils.h"]] ${ARGN})

  # Building a suite directly must also build its dynamically loaded plugins and
  # operators. Only backends available to the native API enable cases.
  get_property(runtime_targets GLOBAL PROPERTY DEEPMD_RUNTIME_TARGETS)
  add_dependencies(${target} ${runtime_targets})
  if(TARGET deepmd_backend_tf)
    target_compile_definitions(${target} PRIVATE BUILD_TENSORFLOW)
  endif()
  if(TARGET deepmd_backend_pt)
    target_compile_definitions(${target} PRIVATE BUILD_PYTORCH)
    target_link_libraries(${target} PRIVATE "${TORCH_LIBRARIES}")
    if(DEEPMD_PT_CUDA)
      target_compile_definitions(${target} PRIVATE DEEPMD_TORCH_HAS_CUDA)
    endif()
  endif()
  if(TARGET deepmd_backend_jax)
    target_compile_definitions(${target} PRIVATE BUILD_JAX)
  endif()
  if(TARGET deepmd_backend_pd)
    target_compile_definitions(${target} PRIVATE BUILD_PADDLE)
  endif()
endfunction()
