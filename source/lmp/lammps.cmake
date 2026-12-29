# All integrations need the numeric release date. LAMMPS CMake helpers expose
# different version formats across releases.
function(deepmd_lammps_version header result)
  get_filename_component(header "${header}" ABSOLUTE)
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
  endif()
  file(STRINGS "${header}" line REGEX "^#define[ \t]+LAMMPS_VERSION[ \t]+")
  if(NOT line MATCHES "\"([0-9]+) ([A-Za-z]+) ([0-9]+)\"")
    message(FATAL_ERROR "Cannot read LAMMPS version from ${header}: ${line}")
  endif()
  set(day "${CMAKE_MATCH_1}")
  set(year "${CMAKE_MATCH_3}")
  set(months
      x
      Jan
      Feb
      Mar
      Apr
      May
      Jun
      Jul
      Aug
      Sep
      Oct
      Nov
      Dec)
  list(FIND months "${CMAKE_MATCH_2}" month)
  if(month LESS 1)
    message(FATAL_ERROR "Unknown LAMMPS month in ${header}: ${line}")
  endif()
  if(day MATCHES "^[0-9]$")
    set(day "0${day}")
  endif()
  if(month LESS 10)
    set(month "0${month}")
  endif()
  set(${result}
      "${year}${month}${day}"
      PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
  deepmd_lammps_version("../version.h" version)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E echo "${version}")
  return()
endif()

set(DEEPMD_LMP_SOURCES
    compute_deepmd_fparam_dedn.cpp
    compute_deeptensor_atom.cpp
    fix_dplr.cpp
    model_deviation.cpp
    pair_base.cpp
    pair_deepmd.cpp
    pair_deepspin.cpp
    pair_dpa4spin.cpp
    pppm_dplr.cpp
    pt2_metadata.cpp)
set(DEEPMD_LMP_KOKKOS_SOURCES pair_deepmd_kokkos.cpp pair_dpa4spin_kokkos.cpp)
list(TRANSFORM DEEPMD_LMP_SOURCES PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
list(TRANSFORM DEEPMD_LMP_KOKKOS_SOURCES PREPEND "${CMAKE_CURRENT_LIST_DIR}/")

include("${CMAKE_CURRENT_LIST_DIR}/citations.cmake")

function(
  deepmd_lammps_sources
  target
  src
  version
  kokkos
  kspace
  ttm)
  set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  deepmd_citation_header("${CMAKE_CURRENT_BINARY_DIR}/deepmd_citations.h")
  configure_file("${root}/deepmd_version.h.in" deepmd_version.h @ONLY)
  if(NOT EXISTS "${src}/json.h")
    configure_file("${root}/../3rdparty/json.hpp" deepmd_json.h COPYONLY)
  endif()
  target_sources(${target} PRIVATE ${DEEPMD_LMP_SOURCES})
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target}
                             PRIVATE "LAMMPS_VERSION_NUMBER=${version}")
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
                                               "${root}" "${src}/KSPACE")
  if(kokkos)
    target_sources(${target} PRIVATE ${DEEPMD_LMP_KOKKOS_SOURCES})
  endif()

  # PPPMDPLR inherits PPPM and the temperature parameter uses FixTTM RTTI.
  # Source-only plugins supply both implementations when no host is specified.
  if(NOT kspace)
    target_sources(
      ${target}
      PRIVATE "${src}/KSPACE/pppm.cpp" "${src}/KSPACE/fft3d.cpp"
              "${src}/KSPACE/fft3d_wrap.cpp" "${src}/KSPACE/remap.cpp"
              "${src}/KSPACE/remap_wrap.cpp")
  endif()
  if(version GREATER_EQUAL 20210831 AND EXISTS "${src}/EXTRA-FIX/fix_ttm.cpp")
    target_include_directories(${target} PRIVATE "${src}/EXTRA-FIX")
    if(NOT ttm)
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
