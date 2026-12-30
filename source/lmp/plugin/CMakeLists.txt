option(DEEPMD_LAMMPS_KOKKOS
       "Build the Kokkos device pair style in the LAMMPS plugin" OFF)
if(DEEPMD_LAMMPS_KOKKOS)
  set(CMAKE_CXX_EXTENSIONS OFF)
  find_package(Kokkos CONFIG REQUIRED COMPONENTS separable_compilation)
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
if(lmp_build AND EXISTS "${lmp_build}/CMakeCache.txt")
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
      PKG_KSPACE
      FFT_SINGLE
      PKG_EXTRA-FIX
      PKG_KOKKOS
      KOKKOS_PREC
      KOKKOS_LAYOUT
      Kokkos_COMPILE_LAUNCHER
      Kokkos_NVCC_WRAPPER)
  # FetchContent can provide a second checkout of the host release.
  deepmd_lammps_version("${host_CMAKE_HOME_DIRECTORY}/../src/version.h"
                        host_version)
  if(NOT host_version STREQUAL LAMMPS_VERSION_NUMBER)
    message(
      FATAL_ERROR
        "LAMMPS build ${lmp_build} uses ${host_version}, expected ${LAMMPS_VERSION_NUMBER}"
    )
  endif()
endif()

# The Python loader and SDK require distinct module names. Both use the same
# compiled styles and plugin entry point.
add_library(deepmd_lmp_objects OBJECT deepmdplugin.cpp)
set_target_properties(deepmd_lmp_objects PROPERTIES POSITION_INDEPENDENT_CODE
                                                    ON)
deepmd_target_defaults(deepmd_lmp_objects)
deepmd_lammps_sources(
  deepmd_lmp_objects "${lmp_src}" "${LAMMPS_VERSION_NUMBER}"
  "${DEEPMD_LAMMPS_KOKKOS}" "${host_PKG_KSPACE}" "${host_PKG_EXTRA-FIX}")
target_include_directories(deepmd_lmp_objects PRIVATE "${lmp_src}"
                                                      "${lmp_src}/PLUGIN")
target_compile_definitions(deepmd_lmp_objects PRIVATE LMPPLUGIN)

if(DP_USING_C_API)
  target_link_libraries(deepmd_lmp_objects PRIVATE ${LIB_DEEPMD_C})
  if("$ENV{LMP_CXX11_ABI_0}" STREQUAL "1")
    target_compile_definitions(deepmd_lmp_objects
                               PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
  endif()
  if(NOT DEEPMD_LAMMPS_KOKKOS)
    target_precompile_headers(deepmd_lmp_objects PRIVATE [["deepmd.hpp"]])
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
if(NOT DEFINED host_BUILD_MPI)
  set(host_BUILD_MPI "${MPI_CXX_FOUND}")
endif()
if(NOT lmp_installed AND host_BUILD_MPI)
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
elseif(NOT lmp_installed)
  target_include_directories(deepmd_lmp_objects PRIVATE "${lmp_src}/STUBS")
endif()
if(host_LAMMPS_SIZES)
  string(TOUPPER "${host_LAMMPS_SIZES}" sizes)
  target_compile_definitions(deepmd_lmp_objects PRIVATE LAMMPS_${sizes})
endif()
if(host_PKG_KSPACE AND host_FFT_SINGLE)
  target_compile_definitions(deepmd_lmp_objects PRIVATE FFT_SINGLE)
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
  if(LAMMPS_VERSION_NUMBER GREATER_EQUAL 20220324)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp")
    set(autoload "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp/dpplugin.so")
    file(
      CREATE_LINK
      "../${CMAKE_SHARED_MODULE_PREFIX}deepmd_lmp${CMAKE_SHARED_MODULE_SUFFIX}"
      "${autoload}" SYMBOLIC)
    install(
      FILES "${autoload}"
      DESTINATION lib/deepmd_lmp
      ${DEEPMD_SDK_COMPONENT})
  endif()
endif()
