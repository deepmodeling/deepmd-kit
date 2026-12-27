# Include at the end of the LAMMPS cmake/CMakeLists.txt.
include("${CMAKE_CURRENT_LIST_DIR}/lammps.cmake")
find_package(DeePMD CONFIG REQUIRED)
get_target_property(BACKEND_INCLUDE_DIRS DeePMD::deepmd_c
                    INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(_deepmd_c DeePMD::deepmd_c LOCATION)
get_filename_component(BACKEND_LIBRARY_PATH "${_deepmd_c}" DIRECTORY)
get_filename_component(DEEPMD_RUNTIME_PREFIX "${BACKEND_LIBRARY_PATH}"
                       DIRECTORY)

deepmd_lammps_version("${LAMMPS_SOURCE_DIR}/version.h" LAMMPS_VERSION_NUMBER)
deepmd_lammps_sources(lammps "${LAMMPS_SOURCE_DIR}" "${LAMMPS_VERSION_NUMBER}"
                      "${PKG_KOKKOS}" "${PKG_KSPACE}" "${PKG_EXTRA-FIX}")
target_link_libraries(lammps PRIVATE DeePMD::deepmd_c)
if(PKG_KOKKOS
   AND TARGET DeePMD::deepmd
   AND EXISTS "${BACKEND_INCLUDE_DIRS}/deepmd/canonical_binding.h"
   AND EXISTS "${BACKEND_INCLUDE_DIRS}/deepmd/canonical_profile.h")
  deepmd_lammps_binding(lammps DeePMD::deepmd)
endif()

# LAMMPS discovers style declarations in the package's top-level headers.
registerstyles("${CMAKE_CURRENT_LIST_DIR}")
generatestyleheaders("${LAMMPS_STYLE_HEADERS_DIR}")
if(COMMAND generatestylesources)
  generatestylesources("${LAMMPS_STYLE_HEADERS_DIR}")
endif()
