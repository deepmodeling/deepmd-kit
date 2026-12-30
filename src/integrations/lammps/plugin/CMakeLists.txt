# A release date alone does not distinguish maintenance updates.
function(deepmd_lammps_version header result)
  get_filename_component(header "${header}" ABSOLUTE)
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${header}")
  file(STRINGS "${header}" lines
       REGEX "^#define[ \t]+LAMMPS_(VERSION|UPDATE)[ \t]+")
  if(NOT lines MATCHES "LAMMPS_VERSION[ \t]+\"[0-9]+ [A-Za-z]+ [0-9]+\"")
    message(FATAL_ERROR "Cannot read LAMMPS version from ${header}")
  endif()
  list(TRANSFORM lines REPLACE "^[^\"]*\"([^\"]*)\".*" "\\1")
  list(JOIN lines " " version)
  set(${result}
      "${version}"
      PARENT_SCOPE)
endfunction()

deepmd_lammps_version("${lmp_src}/version.h" lmp_version)
message(STATUS "LAMMPS plugin for ${lmp_version} at ${lmp_src}")

option(
  DEEPMD_LAMMPS_KOKKOS
  "Build deepmd/kk and dpa4spin/kk for LAMMPS with Kokkos. Both styles require CUDA at runtime."
  OFF)
if(DEEPMD_LAMMPS_KOKKOS)
  set(CMAKE_CXX_EXTENSIONS OFF)
  find_package(Kokkos CONFIG REQUIRED COMPONENTS separable_compilation)
  set(kokkos_gpu_flags Kokkos_ENABLE_CUDA Kokkos_ENABLE_HIP Kokkos_ENABLE_SYCL
                       Kokkos_ENABLE_OPENMPTARGET)
endif()

# The LAMMPS build owns the ABI and package selection. Both bundled Kokkos
# exports live two directories below that build. A standalone Kokkos build can
# have the same layout but does not define the LAMMPS package option.
set(lmp_build "${LAMMPS_DIR}")
if(DEEPMD_LAMMPS_KOKKOS AND NOT lmp_build)
  get_filename_component(kokkos_build "${Kokkos_DIR}/../.." ABSOLUTE)
  if(EXISTS "${kokkos_build}/CMakeCache.txt")
    load_cache("${kokkos_build}" READ_WITH_PREFIX bundled_ PKG_KOKKOS)
    if(DEFINED bundled_PKG_KOKKOS)
      set(lmp_build "${kokkos_build}")
    endif()
  endif()
endif()
if(lmp_build)
  if(NOT EXISTS "${lmp_build}/CMakeCache.txt")
    message(
      FATAL_ERROR "Missing LAMMPS build cache: ${lmp_build}/CMakeCache.txt")
  endif()
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${lmp_build}/CMakeCache.txt")
  load_cache(
    "${lmp_build}"
    READ_WITH_PREFIX
      host_
      CMAKE_HOME_DIRECTORY
      BUILD_MPI
      MPI_CXX_HEADER_DIR
      MPI_CXX_COMPILE_DEFINITIONS
      LAMMPS_SIZES
      LAMMPS_LONGLONG_TO_LONG
      PKG_EXTRA-FIX
      PKG_KOKKOS
      KOKKOS_PREC
      KOKKOS_LAYOUT
      ${kokkos_gpu_flags}
      Kokkos_COMPILE_LAUNCHER
      Kokkos_NVCC_WRAPPER)
  # FetchContent can provide a second checkout of the host release.
  deepmd_lammps_version("${host_CMAKE_HOME_DIRECTORY}/../src/version.h"
                        host_version)
  if(NOT host_version STREQUAL lmp_version)
    message(
      FATAL_ERROR
        "LAMMPS build ${lmp_build} uses ${host_version}, expected ${lmp_version}"
    )
  endif()
endif()

# The Python loader and SDK require distinct module names. Both use the same
# compiled styles and plugin entry point.
add_library(deepmd_lmp_objects OBJECT deepmdplugin.cpp)
set_target_properties(deepmd_lmp_objects PROPERTIES POSITION_INDEPENDENT_CODE
                                                    ON)
deepmd_target_defaults(deepmd_lmp_objects)
deepmd_lammps_sources(deepmd_lmp_objects "${lmp_src}" "${DEEPMD_LAMMPS_KOKKOS}"
                      "${host_PKG_EXTRA-FIX}")
target_include_directories(deepmd_lmp_objects PRIVATE "${lmp_src}"
                                                      "${lmp_src}/PLUGIN")

if(DP_USING_C_API)
  target_link_libraries(deepmd_lmp_objects PRIVATE ${LIB_DEEPMD_C})
  if("$ENV{LMP_CXX11_ABI_0}" STREQUAL "1")
    message(STATUS "LAMMPS C API plugin: forcing _GLIBCXX_USE_CXX11_ABI=0")
    target_compile_definitions(deepmd_lmp_objects
                               PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
  else()
    message(STATUS "LAMMPS C API plugin: no libstdc++ ABI override")
  endif()
  if(NOT DEEPMD_LAMMPS_KOKKOS)
    target_precompile_headers(deepmd_lmp_objects PRIVATE
                              [["deepmd/deepmd.hpp"]])
  endif()
else()
  target_link_libraries(deepmd_lmp_objects PRIVATE ${LIB_DEEPMD_CC})
  target_compile_definitions(deepmd_lmp_objects PRIVATE DP_USE_CXX_API)
endif()

# Consume compile requirements transitively without linking another copy of a
# runtime that the LAMMPS process already provides.
function(deepmd_plugin_compile_requirements dependency)
  target_include_directories(
    deepmd_lmp_objects SYSTEM
    PRIVATE "$<TARGET_PROPERTY:${dependency},INTERFACE_INCLUDE_DIRECTORIES>")
  foreach(prop IN ITEMS COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FEATURES)
    set_property(
      TARGET deepmd_lmp_objects
      APPEND
      PROPERTY ${prop} "$<TARGET_PROPERTY:${dependency},INTERFACE_${prop}>")
  endforeach()
endfunction()

# MPI symbols resolve against the host. Serial hosts use the same STUBS headers
# even when MPI is present on the build machine.
if(NOT DEFINED host_BUILD_MPI OR host_BUILD_MPI)
  include(MPI)
endif()
if(NOT DEFINED host_BUILD_MPI)
  set(host_BUILD_MPI "${MPI_CXX_FOUND}")
  message(
    STATUS
      "LAMMPS plugin: inferring MPI support from the build environment (${host_BUILD_MPI})"
  )
endif()
if(host_BUILD_MPI)
  if(NOT MPI_CXX_FOUND)
    message(FATAL_ERROR "The selected LAMMPS host requires MPI C++ headers")
  endif()
  if(host_MPI_CXX_HEADER_DIR AND MPI_CXX_HEADER_DIR)
    file(REAL_PATH "${host_MPI_CXX_HEADER_DIR}" host_mpi)
    file(REAL_PATH "${MPI_CXX_HEADER_DIR}" plugin_mpi)
    if(NOT host_mpi STREQUAL plugin_mpi)
      message(
        FATAL_ERROR
          "LAMMPS uses MPI headers in ${host_mpi}, plugin uses ${plugin_mpi}")
    endif()
  endif()
  deepmd_plugin_compile_requirements(MPI::MPI_CXX)
  target_compile_definitions(deepmd_lmp_objects
                             PRIVATE ${host_MPI_CXX_COMPILE_DEFINITIONS})
  if(host_LAMMPS_LONGLONG_TO_LONG)
    target_compile_definitions(deepmd_lmp_objects
                               PRIVATE LAMMPS_LONGLONG_TO_LONG)
  endif()
else()
  target_include_directories(deepmd_lmp_objects PRIVATE "${lmp_src}/STUBS")
endif()
if(host_LAMMPS_SIZES)
  string(TOUPPER "${host_LAMMPS_SIZES}" sizes)
  target_compile_definitions(deepmd_lmp_objects PRIVATE LAMMPS_${sizes})
endif()

set(plugins)
if(BUILD_PY_IF)
  list(APPEND plugins deepmd_lmpplugin)
endif()
if(DEEPMD_INSTALL_SDK OR NOT BUILD_PY_IF)
  list(APPEND plugins deepmd_lmp)
endif()
foreach(plugin IN LISTS plugins)
  add_library(${plugin} MODULE)
  deepmd_target_defaults(${plugin})
  target_link_libraries(${plugin} PRIVATE deepmd_lmp_objects)
  if(APPLE)
    target_link_options(${plugin} PRIVATE "LINKER:-undefined,dynamic_lookup")
    deepmd_set_client_rpath(${plugin} "@loader_path" "@loader_path/..")
  else()
    # $ORIGIN can be lib or the autoload link's directory lib/deepmd_lmp.
    deepmd_set_client_rpath(${plugin} "$ORIGIN" "$ORIGIN/..")
  endif()
endforeach()

if(DEEPMD_LAMMPS_KOKKOS)
  include(kokkos.cmake)
endif()

if(BUILD_PY_IF)
  set_property(TARGET deepmd_lmpplugin PROPERTY DEEPMD_LMP_VERSION
                                                "${lmp_version}")
  install(
    TARGETS deepmd_lmpplugin
    DESTINATION deepmd/lib
    COMPONENT python)
endif()
if(DEEPMD_INSTALL_SDK)
  install(
    TARGETS deepmd_lmp
    DESTINATION lib
    ${DEEPMD_SDK_COMPONENT})
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp")
  set(autoload "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp/dpplugin.so")
  file(CREATE_LINK
       "../${CMAKE_SHARED_MODULE_PREFIX}deepmd_lmp${CMAKE_SHARED_MODULE_SUFFIX}"
       "${autoload}" SYMBOLIC)
  install(
    FILES "${autoload}"
    DESTINATION lib/deepmd_lmp
    ${DEEPMD_SDK_COMPONENT})
endif()
