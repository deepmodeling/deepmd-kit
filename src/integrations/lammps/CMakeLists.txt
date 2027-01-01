cmake_minimum_required(VERSION 3.25.2)
project(DeePMD_LAMMPS LANGUAGES CXX)

find_package(DeePMD CONFIG REQUIRED)
find_package(Python 3.13 REQUIRED COMPONENTS Interpreter)
set(LAMMPS_DIR
    ""
    CACHE PATH "Configured LAMMPS build directory")
option(DEEPMD_LAMMPS_KOKKOS "Build CUDA Kokkos pair styles" OFF)
if(NOT EXISTS "${LAMMPS_DIR}/CMakeCache.txt")
  message(FATAL_ERROR "Set LAMMPS_DIR to the matching LAMMPS build directory.")
endif()
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${LAMMPS_DIR}/CMakeCache.txt")
load_cache(
  "${LAMMPS_DIR}"
  READ_WITH_PREFIX
    host_
    CMAKE_HOME_DIRECTORY
    CMAKE_CXX_FLAGS
    BUILD_MPI
    MPI_CXX_HEADER_DIR
    MPI_CXX_COMPILE_DEFINITIONS
    LAMMPS_SIZES
    LAMMPS_LONGLONG_TO_LONG
    PKG_PLUGIN
    PKG_SPIN
    PKG_EXTRA-FIX
    PKG_KOKKOS
    KOKKOS_PREC
    KOKKOS_LAYOUT
    Kokkos_ENABLE_CUDA
    Kokkos_COMPILE_LAUNCHER
    Kokkos_NVCC_WRAPPER)
if(NOT host_PKG_PLUGIN OR NOT host_LAMMPS_SIZES)
  message(FATAL_ERROR "LAMMPS must enable PKG_PLUGIN and declare LAMMPS_SIZES.")
endif()
file(REAL_PATH "${host_CMAKE_HOME_DIRECTORY}/../src" lmp_src)
file(STRINGS "${lmp_src}/version.h" version
     REGEX "^#define LAMMPS_(VERSION|UPDATE) ")
message(
  STATUS
    "LAMMPS ${version}, ${host_LAMMPS_SIZES}, MPI=${host_BUILD_MPI}, SPIN=${host_PKG_SPIN}, EXTRA-FIX=${host_PKG_EXTRA-FIX}"
)

# The bibliography parser is a standalone, standard-library-only build input.
set(citation_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../python/deepmd/files")
set(bibliography "${CMAKE_CURRENT_SOURCE_DIR}/../../../CITATIONS.bib")
set(header "${CMAKE_CURRENT_BINARY_DIR}/deepmd_citations.h")
add_custom_command(
  OUTPUT "${header}"
  COMMAND
    "${CMAKE_COMMAND}" -E env "PYTHONPATH=${citation_dir}"
    "${Python_EXECUTABLE}" -B -S
    "${CMAKE_CURRENT_SOURCE_DIR}/citations/generate.py" "${bibliography}"
    "${header}"
  DEPENDS citations/generate.py "${citation_dir}/citation.py" "${bibliography}"
  VERBATIM)
add_library(
  deepmd_lmp MODULE
  styles/plugin.cpp
  styles/pair_deepmd.cpp
  styles/pair_settings.cpp
  styles/host_pair.cpp
  styles/compute_deepmd_fparam_dedn.cpp
  styles/compute_deeptensor_atom.cpp
  evaluation/model.cpp
  evaluation/frame.cpp
  evaluation/host_frame.cpp
  evaluation/exchange.cpp
  evaluation/parameter_source.cpp
  deviation/model_deviation.cpp
  deviation/deviation_report.cpp
  "${header}")
target_compile_features(deepmd_lmp PRIVATE cxx_std_17)
target_include_directories(
  deepmd_lmp
  PRIVATE styles
          evaluation
          deviation
          "${CMAKE_CURRENT_SOURCE_DIR}"
          "${CMAKE_CURRENT_BINARY_DIR}"
          "${lmp_src}"
          "${lmp_src}/PLUGIN")
target_link_libraries(deepmd_lmp PRIVATE DeePMD::c)
string(TOUPPER "${host_LAMMPS_SIZES}" sizes)
target_compile_definitions(deepmd_lmp PRIVATE LAMMPS_${sizes})
if(host_CMAKE_CXX_FLAGS MATCHES "-D_GLIBCXX_USE_CXX11_ABI=([01])")
  target_compile_definitions(deepmd_lmp
                             PRIVATE _GLIBCXX_USE_CXX11_ABI=${CMAKE_MATCH_1})
endif()
if(host_LAMMPS_LONGLONG_TO_LONG)
  target_compile_definitions(deepmd_lmp PRIVATE LAMMPS_LONGLONG_TO_LONG)
endif()
if(host_PKG_EXTRA-FIX)
  target_compile_definitions(deepmd_lmp PRIVATE DEEPMD_LMP_TTM)
  target_include_directories(deepmd_lmp PRIVATE "${lmp_src}/EXTRA-FIX")
endif()
if(host_PKG_SPIN)
  target_compile_definitions(deepmd_lmp PRIVATE DEEPMD_LMP_SPIN)
endif()

# LAMMPS supplies the MPI and Kokkos symbols at load time.
function(host_requirements dependency)
  target_include_directories(
    deepmd_lmp SYSTEM
    PRIVATE "$<TARGET_PROPERTY:${dependency},INTERFACE_INCLUDE_DIRECTORIES>")
  foreach(prop IN ITEMS COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FEATURES)
    set_property(
      TARGET deepmd_lmp
      APPEND
      PROPERTY ${prop} "$<TARGET_PROPERTY:${dependency},INTERFACE_${prop}>")
  endforeach()
endfunction()

if(host_BUILD_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  if(host_MPI_CXX_HEADER_DIR)
    file(REAL_PATH "${host_MPI_CXX_HEADER_DIR}" host_mpi)
    file(REAL_PATH "${MPI_CXX_HEADER_DIR}" plugin_mpi)
    if(NOT host_mpi STREQUAL plugin_mpi)
      message(
        FATAL_ERROR "LAMMPS uses ${host_mpi} but the plugin uses ${plugin_mpi}")
    endif()
  endif()
  host_requirements(MPI::MPI_CXX)
  target_compile_definitions(deepmd_lmp
                             PRIVATE ${host_MPI_CXX_COMPILE_DEFINITIONS})
else()
  target_include_directories(deepmd_lmp PRIVATE "${lmp_src}/STUBS")
endif()
if(DEEPMD_LAMMPS_KOKKOS)
  include(kokkos/build.cmake)
endif()

if(APPLE)
  target_link_options(deepmd_lmp PRIVATE "LINKER:-undefined,dynamic_lookup")
  set(origin "@loader_path")
else()
  set(origin "$ORIGIN")
endif()
set_target_properties(
  deepmd_lmp
  PROPERTIES BUILD_WITH_INSTALL_RPATH ON
             INSTALL_RPATH
             "${origin};${origin}/..;$<TARGET_FILE_DIR:DeePMD::c>")
install(TARGETS deepmd_lmp DESTINATION lib)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp")
set(autoload "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp/dpplugin.so")
file(CREATE_LINK
     "../${CMAKE_SHARED_MODULE_PREFIX}deepmd_lmp${CMAKE_SHARED_MODULE_SUFFIX}"
     "${autoload}" SYMBOLIC)
install(FILES "${autoload}" DESTINATION lib/deepmd_lmp)
