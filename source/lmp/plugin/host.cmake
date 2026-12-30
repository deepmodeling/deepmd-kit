# SPDX-License-Identifier: LGPL-3.0-or-later

option(DEEPMD_LAMMPS_RESIDENT
       "Build the experimental CUDA step driver for the LAMMPS Kokkos plugin"
       OFF)
option(DEEPMD_LAMMPS_UCP "Use UCP for resident CUDA halo transfers" OFF)
if(DEEPMD_LAMMPS_UCP AND NOT DEEPMD_LAMMPS_RESIDENT)
  message(FATAL_ERROR "DEEPMD_LAMMPS_UCP requires DEEPMD_LAMMPS_RESIDENT=ON")
endif()
if(DEEPMD_LAMMPS_RESIDENT AND (NOT DEEPMD_LAMMPS_KOKKOS OR DP_USING_C_API))
  message(
    FATAL_ERROR
      "DEEPMD_LAMMPS_RESIDENT requires DEEPMD_LAMMPS_KOKKOS=ON and DP_USING_C_API=OFF"
  )
endif()

# Both plugin layouts use the host's package headers and MPI configuration.
if(LAMMPS_DIR AND NOT EXISTS "${LAMMPS_DIR}/CMakeCache.txt")
  find_package(LAMMPS CONFIG REQUIRED)
  if(NOT TARGET LAMMPS::kokkos_plugin OR NOT DEEPMD_LAMMPS_KOKKOS)
    message(
      FATAL_ERROR "Use a LAMMPS Kokkos plugin SDK with DEEPMD_LAMMPS_KOKKOS=ON")
  endif()
  set(lmp_installed TRUE)
  set(lmp_src "${LAMMPS_INCLUDE_DIR}/lammps")
  if(NOT EXISTS "${lmp_src}/KSPACE/pppm.h" OR NOT EXISTS
                                              "${lmp_src}/EXTRA-FIX/fix_ttm.h")
    message(FATAL_ERROR "The installed LAMMPS SDK needs KSPACE and EXTRA-FIX")
  endif()
  set(host_PKG_KSPACE ON)
  set(host_PKG_EXTRA-FIX ON)
  if(TARGET LAMMPS::mpi_stubs)
    set(host_BUILD_MPI OFF)
  else()
    set(host_BUILD_MPI ON)
  endif()
endif()

# Compare the advertised interface versions independently of comments, directive
# spacing and declaration order.
function(deepmd_step_macros header names result)
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
  file(READ "${header}" source)
  string(REGEX REPLACE "//[^\n]*|/[*][^*]*[*]+([^/*][^*]*[*]+)*/" " " source
                       "${source}")
  string(REGEX MATCHALL "(^|\n)[ \t]*#[ \t]*define[ \t]+LMP_KOKKOS_[^\n]+"
               definitions "${source}")
  set(versions)
  foreach(line IN LISTS definitions)
    string(REGEX REPLACE "^[^#]*#[ \t]*define[ \t]+" "" line "${line}")
    string(STRIP "${line}" line)
    string(REGEX REPLACE "[ \t]+" " " line "${line}")
    if(line MATCHES "^LMP_KOKKOS_(${names})( |$)")
      list(APPEND versions "${line}")
    endif()
  endforeach()
  list(SORT versions)
  set(${result}
      "${versions}"
      PARENT_SCOPE)
endfunction()

function(deepmd_kokkos_host target headers)
  if(lmp_installed)
    set(sdk LAMMPS::kokkos_plugin)
    get_target_property(version ${sdk} LAMMPS_KOKKOS_VERSION)
    get_target_property(devices ${sdk} LAMMPS_KOKKOS_DEVICES)
    get_target_property(options ${sdk} LAMMPS_KOKKOS_OPTIONS)
    list(SORT devices)
    list(SORT Kokkos_DEVICES)
    if(NOT version VERSION_EQUAL Kokkos_VERSION OR NOT devices STREQUAL
                                                   Kokkos_DEVICES)
      message(
        FATAL_ERROR "LAMMPS requires Kokkos ${version} with devices ${devices}")
    endif()
    foreach(flag IMPL_VIEW_LEGACY IMPL_CUDA_UNIFIED_MEMORY DEBUG_BOUNDS_CHECK)
      if((flag IN_LIST options AND NOT flag IN_LIST Kokkos_OPTIONS)
         OR (flag IN_LIST Kokkos_OPTIONS AND NOT flag IN_LIST options))
        message(
          FATAL_ERROR "Kokkos ${flag} differs from the installed LAMMPS host")
      endif()
    endforeach()
    target_link_libraries(${target} PRIVATE ${sdk})
    target_compile_definitions(${target} PRIVATE DP_INSTALLED_LAMMPS)
    target_include_directories(${target} PRIVATE "${headers}/KSPACE"
                                                 "${headers}/EXTRA-FIX")
  endif()

  if(NOT DEEPMD_LAMMPS_RESIDENT)
    return()
  endif()
  if(NOT
     (Kokkos_ENABLE_CUDA
      AND host_BUILD_MPI
      AND MPI_CXX_FOUND
      AND MPI_CXX_VERSION_MAJOR GREATER_EQUAL 3))
    message(
      FATAL_ERROR
        "DEEPMD_LAMMPS_RESIDENT requires Kokkos CUDA and an MPI 3 or newer LAMMPS host"
    )
  endif()
  if(lmp_installed)
    get_target_property(defs ${sdk} INTERFACE_COMPILE_DEFINITIONS)
  else()
    get_target_property(defs ${target} COMPILE_DEFINITIONS)
  endif()
  if(NOT "LMP_KOKKOS_DOUBLE_DOUBLE" IN_LIST defs
     OR NOT "LMP_KOKKOS_LAYOUT_LEGACY" IN_LIST defs)
    message(
      FATAL_ERROR
        "DEEPMD_LAMMPS_RESIDENT requires KOKKOS_PREC=double and KOKKOS_LAYOUT=LEGACY"
    )
  endif()
  set(interfaces "${headers}/KOKKOS/verlet_kokkos.h")
  if(host_CMAKE_HOME_DIRECTORY AND NOT lmp_installed)
    file(REAL_PATH "${host_CMAKE_HOME_DIRECTORY}/../src/KOKKOS/verlet_kokkos.h"
         host_driver)
    list(APPEND interfaces "${host_driver}")
  endif()
  list(REMOVE_DUPLICATES interfaces)
  foreach(header IN LISTS interfaces)
    if(NOT EXISTS "${header}")
      message(FATAL_ERROR "Missing LAMMPS step driver header ${header}")
    endif()
    deepmd_step_macros("${header}" "STEP_(DRIVER|BATCH)" signature)
    if(NOT "LMP_KOKKOS_STEP_DRIVER 2" IN_LIST signature)
      message(
        FATAL_ERROR "DEEPMD_LAMMPS_RESIDENT requires LAMMPS step driver v2")
    endif()
    get_filename_component(kokkos_dir "${header}" DIRECTORY)
    set(motion "${kokkos_dir}/kokkos_motion.h")
    if(EXISTS "${motion}")
      deepmd_step_macros("${motion}" "NH_BOUNDARY" nh)
      list(APPEND signature "motion" "${nh}")
    endif()
    set(neighbor "${kokkos_dir}/neighbor_kokkos.h")
    if(EXISTS "${neighbor}")
      deepmd_step_macros("${neighbor}"
                         "(DISTANCE|LAMDA)_SAMPLE|SAMPLE_REFERENCE" sample)
      list(APPEND signature "${sample}")
    endif()
    if(DEFINED host_step_interface AND NOT host_step_interface STREQUAL
                                       signature)
      message(FATAL_ERROR "LAMMPS build and plugin step headers differ")
    endif()
    set(host_step_interface "${signature}")
  endforeach()
  target_compile_features(${target} PRIVATE cxx_std_20)
  target_compile_definitions(${target} PRIVATE DP_LMP_STEP_DRIVER)
  target_sources(
    ${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../resident/step.cpp")
  if(DEEPMD_LAMMPS_UCP)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(DP_UCX REQUIRED IMPORTED_TARGET ucx>=1.16)
    target_compile_definitions(${target} PRIVATE DP_LMP_UCP)
    target_link_libraries(${target} PRIVATE PkgConfig::DP_UCX)
  endif()
endfunction()
