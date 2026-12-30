# Include at the end of the LAMMPS cmake/CMakeLists.txt.
find_package(DeePMD CONFIG REQUIRED)

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/Sources.cmake")

# Populate DeePMD-kit's Git metadata from its own source tree without disturbing
# LAMMPS's PROJECT_SOURCE_DIR or caller-supplied GIT_* overrides.
function(_deepmd_builtin_version)
  set(missing FALSE)
  foreach(field IN ITEMS GIT_SUMM GIT_HASH GIT_BRANCH GIT_DATE)
    if("${${field}}" STREQUAL "")
      set(missing TRUE)
    endif()
    set(_prev_${field} "${${field}}")
  endforeach()
  if(NOT missing)
    return()
  endif()
  set(PROJECT_SOURCE_DIR "${DEEPMD_REPOSITORY_ROOT}")
  include("${DEEPMD_REPOSITORY_ROOT}/cmake/Version.cmake")
  foreach(field IN ITEMS GIT_SUMM GIT_HASH GIT_BRANCH GIT_DATE)
    if("${_prev_${field}}" STREQUAL "" AND NOT "${${field}}" STREQUAL "")
      set(${field}
          "${${field}}"
          PARENT_SCOPE)
    endif()
  endforeach()
endfunction()
_deepmd_builtin_version()

include("${CMAKE_CURRENT_LIST_DIR}/lammps.cmake")
deepmd_lammps_sources(lammps "${LAMMPS_SOURCE_DIR}" "${PKG_KOKKOS}"
                      "${PKG_EXTRA-FIX}")
target_link_libraries(lammps PRIVATE DeePMD::deepmd_c)
if(PKG_KOKKOS AND TARGET DeePMD::deepmd)
  deepmd_lammps_binding(lammps DeePMD::deepmd)
endif()

# LAMMPS discovers style declarations in the package's top-level headers.
registerstyles("${CMAKE_CURRENT_LIST_DIR}")
generatestyleheaders("${LAMMPS_STYLE_HEADERS_DIR}")
generatestylesources("${LAMMPS_STYLE_HEADERS_DIR}")
