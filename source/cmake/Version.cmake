# Only the translation units that print the build summary or check the model
# schema include this header. The public copy records its installation prefix.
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

set(model_version_file "${PROJECT_SOURCE_DIR}/config/MODEL_VER")
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${model_version_file}")
file(STRINGS "${model_version_file}" MODEL_VERSION LIMIT_COUNT 1)
message(STATUS "Supported model version: ${MODEL_VERSION}")

foreach(field IN ITEMS TensorFlow_INCLUDE_DIRS TensorFlow_LIBRARY
                       TORCH_LIBRARIES PADDLE_LIBRARIES)
  deepmd_delivery_paths(report_${field} ${${field}})
endforeach()

if(DEEPMD_C_ROOT)
  set(DEEPMD_RUNTIME_PREFIX "${DEEPMD_C_ROOT}")
else()
  set(DEEPMD_RUNTIME_PREFIX "linked runtime")
  if(BUILD_CPP_IF)
    configure_file(api_cc/include/version.h.in api_cc/version.h @ONLY)
  endif()
endif()
