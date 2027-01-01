# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(
  deepmd_lmp
  PRIVATE styles/plugin.cpp
          styles/pair_deepmd.cpp
          styles/pair_settings.cpp
          styles/host_pair.cpp
          styles/compute_deepmd_fparam_dedn.cpp
          styles/compute_deeptensor_atom.cpp
          evaluation/model.cpp
          evaluation/submission.cpp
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
