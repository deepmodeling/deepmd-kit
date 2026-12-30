set(DEEPMD_LMP_SOURCES
    compute_deepmd_fparam_dedn.cpp
    compute_deeptensor_atom.cpp
    model_deviation.cpp
    pair_base.cpp
    pair_deepmd.cpp
    pair_deepspin.cpp
    pair_dpa4spin.cpp
    parameter_source.cpp)
set(DEEPMD_LMP_KOKKOS_SOURCES pair_deepmd_kokkos.cpp pair_dpa4spin_kokkos.cpp)
list(TRANSFORM DEEPMD_LMP_SOURCES PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
list(TRANSFORM DEEPMD_LMP_KOKKOS_SOURCES PREPEND "${CMAKE_CURRENT_LIST_DIR}/")

# The plugin and the make package share the generated headers. Defer the Python
# interpreter requirement until a LAMMPS target needs the references, while
# forwarding explicit FindPython selectors and an external host's Python3 path.
set(DEEPMD_LMP_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
set(DEEPMD_LMP_CITATIONS "${DEEPMD_LMP_BINARY_DIR}/deepmd_citations.h")
foreach(field IN ITEMS GIT_SUMM GIT_HASH GIT_BRANCH GIT_DATE)
  string(REPLACE "\\" "\\\\" value "${${field}}")
  string(REPLACE "\n" "\\n" value "${value}")
  string(REPLACE "\r" "\\r" LMP_${field} "${value}")
endforeach()
configure_file("${CMAKE_CURRENT_LIST_DIR}/deepmd_version.h.in" deepmd_version.h
               @ONLY ESCAPE_QUOTES)
set(_deepmd_citations_args
    "-Dpython_source=${DEEPMD_PYTHON_SOURCE_DIR}"
    "-Dpython_version=${DEEPMD_PYTHON_VERSION}"
    "-Doutput=${DEEPMD_LMP_CITATIONS}")
if(Python_EXECUTABLE)
  list(APPEND _deepmd_citations_args "-DPython_EXECUTABLE=${Python_EXECUTABLE}")
elseif(
  NOT Python_ROOT
  AND NOT Python_ROOT_DIR
  AND Python3_EXECUTABLE)
  list(APPEND _deepmd_citations_args
       "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}")
endif()
foreach(
  _deepmd_selector IN
  ITEMS Python_ROOT
        Python_ROOT_DIR
        Python_FIND_STRATEGY
        Python_FIND_VIRTUALENV
        Python_FIND_REGISTRY
        Python_FIND_FRAMEWORK
        Python_FIND_UNVERSIONED_NAMES
        CMAKE_PREFIX_PATH)
  if(DEFINED ${_deepmd_selector} AND NOT "${${_deepmd_selector}}" STREQUAL "")
    string(REPLACE ";" "\\;" _deepmd_value "${${_deepmd_selector}}")
    list(APPEND _deepmd_citations_args "-D${_deepmd_selector}=${_deepmd_value}")
  endif()
endforeach()
add_custom_command(
  OUTPUT "${DEEPMD_LMP_CITATIONS}"
  COMMAND "${CMAKE_COMMAND}" ${_deepmd_citations_args} -P
          "${CMAKE_CURRENT_LIST_DIR}/citations.cmake"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/citations.cmake"
          "${CMAKE_CURRENT_LIST_DIR}/generate_citations.py"
          "${DEEPMD_REPOSITORY_ROOT}/CITATIONS.bib"
          "${DEEPMD_PYTHON_SOURCE_DIR}/deepmd/citation.py"
          "${DEEPMD_PYTHON_SOURCE_DIR}/deepmd/resources.py"
  VERBATIM)
unset(_deepmd_citations_args)
unset(_deepmd_selector)
unset(_deepmd_value)
add_custom_target(deepmd_lmp_citations DEPENDS "${DEEPMD_LMP_CITATIONS}")

function(deepmd_lammps_sources target src kokkos host_extra_fix)
  set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  add_dependencies(${target} deepmd_lmp_citations)
  target_sources(${target} PRIVATE ${DEEPMD_LMP_SOURCES})
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_include_directories(${target} PRIVATE "${DEEPMD_LMP_BINARY_DIR}"
                                               "${root}")
  if(kokkos)
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_sources(${target} PRIVATE ${DEEPMD_LMP_KOKKOS_SOURCES})
    target_include_directories(${target} PRIVATE "${root}/kokkos")
  endif()

  # The adapter reads the protected FixTTM temperature grid and requires FixTTM
  # RTTI even when the host does not build EXTRA-FIX.
  if(EXISTS "${src}/EXTRA-FIX/fix_ttm.h" AND EXISTS
                                             "${src}/EXTRA-FIX/fix_ttm.cpp")
    target_compile_definitions(${target} PRIVATE DEEPMD_LMP_TTM)
    target_include_directories(${target} PRIVATE "${src}/EXTRA-FIX")
    if(NOT host_extra_fix)
      target_sources(${target} PRIVATE "${src}/EXTRA-FIX/fix_ttm.cpp")
    endif()
  endif()
endfunction()

# Canonical bindings exchange pointers and integers with the core library. Only
# the linker file is required. The C plugin retains the C++ ABI of its host and
# does not consume the numerical kernel link interface.
function(deepmd_lammps_binding target core)
  target_link_libraries(${target} PRIVATE "$<TARGET_LINKER_FILE:${core}>")
  target_compile_definitions(${target} PRIVATE DEEPMD_CANONICAL_BINDING)
endfunction()
