# Record the build identity in Python metadata and the native SDK.
find_package(Git QUIET)
if(Git_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" describe --tags --dirty
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE GIT_SUMM
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" log -1 --format=%h%n%ci
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE git_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(git_commit MATCHES "^([0-9a-f]+)\n(.+)")
    set(GIT_HASH "${CMAKE_MATCH_1}")
    set(GIT_DATE "${CMAKE_MATCH_2}")
  endif()
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --abbrev-ref HEAD
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE GIT_BRANCH
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()

if(DEEPMD_C_ROOT)
  set(DEEPMD_RUNTIME_PREFIX "${DEEPMD_C_ROOT}")
else()
  set(DEEPMD_RUNTIME_PREFIX "linked runtime")
  if(BUILD_CPP_IF)
    deepmd_delivery_paths(report_TORCH_LIBRARIES ${TORCH_LIBRARIES})
    configure_file(api_cc/include/version.h.in api_cc/version.h @ONLY)
  endif()
endif()
