if(DEEPMD_C_ROOT)
  set(DEEPMD_RUNTIME_PREFIX "${DEEPMD_C_ROOT}")
else()
  set(DEEPMD_RUNTIME_PREFIX "linked runtime")
endif()

# A source archive may be extracted inside an unrelated checkout. Use the
# distribution metadata or the tag expanded by Git's export-subst attribute.
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/.git")
  if(EXISTS "${PROJECT_SOURCE_DIR}/PKG-INFO")
    file(
      STRINGS "${PROJECT_SOURCE_DIR}/PKG-INFO" source_version
      LIMIT_COUNT 1
      REGEX "^Version: ")
  elseif(EXISTS "${PROJECT_SOURCE_DIR}/.git_archival.txt")
    file(
      STRINGS "${PROJECT_SOURCE_DIR}/.git_archival.txt" source_version
      LIMIT_COUNT 1
      REGEX "^describe-name: ")
  endif()
  if(source_version MATCHES
     "^(Version|describe-name): (v?[0-9][0-9A-Za-z_.+-]*)$")
    set(GIT_SUMM "${CMAKE_MATCH_2}")
  endif()
  return()
endif()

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
