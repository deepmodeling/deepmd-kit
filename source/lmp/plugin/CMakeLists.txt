if(DEFINED LAMMPS_SOURCE_ROOT OR DEFINED LAMMPS_VERSION)
  message(STATUS "enable LAMMPS plugin mode")
  add_library(lammps_interface INTERFACE)
  if(DEFINED LAMMPS_VERSION)
    cmake_minimum_required(VERSION 3.25.2)
    include(FetchContent)
    FetchContent_Declare(
      lammps_download
      GIT_REPOSITORY https://github.com/lammps/lammps
      GIT_TAG ${LAMMPS_VERSION})
    message(STATUS "STARTING DOWNLOAD LAMMPS TO: "
                   ${CMAKE_BINARY_DIR}/_deps/lammps_download-src)
    FetchContent_MakeAvailable(lammps_download)
    set(LAMMPS_SOURCE_ROOT ${CMAKE_BINARY_DIR}/_deps/lammps_download-src)
  endif()
  set(LAMMPS_HEADER_DIR ${LAMMPS_SOURCE_ROOT}/src)
  message(STATUS "LAMMPS_HEADER_DIR is ${LAMMPS_HEADER_DIR}")

  target_include_directories(lammps_interface INTERFACE ${LAMMPS_HEADER_DIR})

  if("$ENV{DP_USE_MPICH2}" STREQUAL "1")
    # See https://stackoverflow.com/a/47976518/9567349
    set(MPI_EXECUTABLE_SUFFIX ".mpich")
  endif()

  find_package(MPI)
  if(MPI_FOUND)
    set(LAMMPS_MPI_INCLUDE_DIRS ${MPI_CXX_INCLUDE_DIRS})
    # LAMMPS has linked MPI; do not link twice
    # target_link_libraries(lammps_interface INTERFACE MPI::MPI_CXX)
    target_include_directories(lammps_interface
                               INTERFACE ${LAMMPS_MPI_INCLUDE_DIRS})
  else()
    # Use LAMMPS serial mpi.h header
    target_include_directories(lammps_interface
                               INTERFACE "${LAMMPS_HEADER_DIR}/STUBS")
  endif()

  # get_lammps_version
  # https://github.com/lammps/lammps/blob/c2a12f97c5f665852fb38fdd4922f7dd2e77a0a1/cmake/Modules/LAMMPSUtils.cmake#L27-L46
  # include(${LAMMPS_SOURCE_ROOT}/cmake/Modules/LAMMPSUtils.cmake) Since May 15,
  # 2025, the output of get_lammps_version is changed. We vendor the old
  # get_lammps_version
  # https://github.com/lammps/lammps/commit/b3e7121535863df3db487cd3e6a68c080bf2a6b4#diff-1214db0d1c015a50103f61f8ff7896053dec7ebc1edb930d6ef8bb07282f52abR75

  function(_get_lammps_version version_header variable)
    file(STRINGS ${version_header} line REGEX LAMMPS_VERSION)
    set(MONTHS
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
    string(REGEX
           REPLACE "#define LAMMPS_VERSION \"([0-9]+) ([A-Za-z]+) ([0-9]+)\""
                   "\\1" day "${line}")
    string(REGEX
           REPLACE "#define LAMMPS_VERSION \"([0-9]+) ([A-Za-z]+) ([0-9]+)\""
                   "\\2" month "${line}")
    string(REGEX
           REPLACE "#define LAMMPS_VERSION \"([0-9]+) ([A-Za-z]+) ([0-9]+)\""
                   "\\3" year "${line}")
    string(STRIP ${day} day)
    string(STRIP ${month} month)
    string(STRIP ${year} year)
    list(FIND MONTHS "${month}" month)
    string(LENGTH ${day} day_length)
    string(LENGTH ${month} month_length)
    if(day_length EQUAL 1)
      set(day "0${day}")
    endif()
    if(month_length EQUAL 1)
      set(month "0${month}")
    endif()
    set(${variable}
        "${year}${month}${day}"
        PARENT_SCOPE)
  endfunction()

  _get_lammps_version(${LAMMPS_HEADER_DIR}/version.h LAMMPS_VERSION_NUMBER)
  set(LAMMPS_VERSION_NUMBER
      ${LAMMPS_VERSION_NUMBER}
      PARENT_SCOPE)
  message(STATUS "LAMMPS version is ${LAMMPS_VERSION_NUMBER}")

  configure_file("../deepmd_version.h.in"
                 "${CMAKE_CURRENT_BINARY_DIR}/deepmd_version.h" @ONLY)

  file(
    GLOB
    LMP_SRC
    deepmdplugin.cpp
    ../*.cpp
    ${LAMMPS_SOURCE_ROOT}/src/KSPACE/pppm.cpp # for pppm_dplr
    ${LAMMPS_SOURCE_ROOT}/src/KSPACE/fft3d.cpp
    ${LAMMPS_SOURCE_ROOT}/src/KSPACE/fft3d_wrap.cpp
    ${LAMMPS_SOURCE_ROOT}/src/KSPACE/remap.cpp
    ${LAMMPS_SOURCE_ROOT}/src/KSPACE/remap_wrap.cpp)
  if(LAMMPS_VERSION_NUMBER GREATER 20210831)
    list(APPEND LMP_SRC ${LAMMPS_SOURCE_ROOT}/src/EXTRA-FIX/fix_ttm.cpp
    )# for ttm
  endif()

  set(libname "deepmd_lmp")
  if(BUILD_PY_IF)
    set(libname "${libname}plugin")
  endif()

  add_library(${libname} MODULE ${LMP_SRC})

  option(DEEPMD_LAMMPS_KOKKOS
         "Build the Kokkos device pair style in the LAMMPS plugin" OFF)
  if(DEEPMD_LAMMPS_KOKKOS)
    find_package(Kokkos CONFIG REQUIRED)
    target_compile_definitions(${libname} PRIVATE LMP_KOKKOS)
    target_include_directories(${libname} PRIVATE ${LAMMPS_HEADER_DIR}/KOKKOS)

    # The Kokkos launcher redirects these sources to nvcc for their device pass,
    # and nvcc's host compiler does not inherit the include path that an
    # mpiCC-style wrapper adds implicitly: without it LAMMPS' "mpi.h" is not
    # found. Ask the wrapper for the path when FindMPI, which treats such a
    # wrapper as self-sufficient, reports none.
    find_package(MPI QUIET COMPONENTS CXX)
    # FindMPI reports include *directories*; the wrapper probe reports complete
    # ``-I`` flags. Keep the two apart: passing a bare directory as a compile
    # option makes the compiler read it as a second input file.
    set(_mpi_include_dirs ${MPI_CXX_INCLUDE_DIRS})
    set(_mpi_include_flags "")
    if(NOT _mpi_include_dirs AND MPI_CXX_COMPILER)
      foreach(_mpi_probe "--showme:compile" "-show")
        execute_process(
          COMMAND ${MPI_CXX_COMPILER} ${_mpi_probe}
          OUTPUT_VARIABLE _mpi_probe_output
          ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_mpi_probe_output)
          separate_arguments(_mpi_probe_output UNIX_COMMAND
                             "${_mpi_probe_output}")
          foreach(_mpi_flag IN LISTS _mpi_probe_output)
            if(_mpi_flag MATCHES "^-I")
              list(APPEND _mpi_include_flags "${_mpi_flag}")
            endif()
          endforeach()
          if(_mpi_include_flags)
            break()
          endif()
        endif()
      endforeach()
    endif()
    if(_mpi_include_dirs)
      target_include_directories(${libname} PRIVATE ${_mpi_include_dirs})
    endif()
    if(_mpi_include_flags)
      target_compile_options(${libname} PRIVATE ${_mpi_include_flags})
    endif()

    # A runtime LAMMPS plugin must use the Kokkos runtime already linked into
    # liblammps. Linking the static Kokkos libraries here creates a second CUDA
    # runtime instance and corrupts its shutdown state when the plugin is
    # unloaded. Import only the compile/link flags needed for Kokkos device
    # code; unresolved Kokkos symbols are resolved by liblammps at load time.
    # Kokkos::kokkos is an umbrella target whose usage requirements may live
    # only on its component targets, notably in LAMMPS build-tree packages. Copy
    # those non-link properties without importing the static runtimes.
    set(_kokkos_interface_targets
        Kokkos::kokkos Kokkos::kokkoscore Kokkos::kokkoscontainers
        Kokkos::kokkosalgorithms Kokkos::kokkossimd)
    foreach(_kokkos_target IN LISTS _kokkos_interface_targets)
      if(TARGET ${_kokkos_target})
        foreach(_kokkos_property IN
                ITEMS INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS
                      LINK_OPTIONS COMPILE_FEATURES)
          get_target_property(_kokkos_value ${_kokkos_target}
                              INTERFACE_${_kokkos_property})
          if(_kokkos_value)
            list(APPEND _kokkos_${_kokkos_property} ${_kokkos_value})
          endif()
        endforeach()
      endif()
    endforeach()
    target_include_directories(${libname} SYSTEM
                               PRIVATE ${_kokkos_INCLUDE_DIRECTORIES})
    target_compile_definitions(${libname}
                               PRIVATE ${_kokkos_COMPILE_DEFINITIONS})
    target_compile_options(${libname} PRIVATE ${_kokkos_COMPILE_OPTIONS})
    target_link_options(${libname} PRIVATE ${_kokkos_LINK_OPTIONS})
    target_compile_features(${libname} PRIVATE ${_kokkos_COMPILE_FEATURES})
    if(TARGET Kokkos::CUDA)
      target_link_libraries(${libname} PRIVATE Kokkos::CUDA)
    endif()
    if(TARGET Kokkos::LIBDL)
      target_link_libraries(${libname} PRIVATE Kokkos::LIBDL)
    endif()
  endif()

  # link: libdeepmd
  if(DP_USING_C_API)
    target_link_libraries(${libname} PUBLIC ${LIB_DEEPMD_C})
    target_precompile_headers(${libname} PUBLIC [["deepmd.hpp"]])
    remove_definitions(-D_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI})
    if("$ENV{LMP_CXX11_ABI_0}" STREQUAL "1")
      add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
    endif()
  else()
    target_link_libraries(${libname} PUBLIC ${LIB_DEEPMD_CC})
    target_compile_definitions(${libname} PUBLIC "DP_USE_CXX_API")
  endif()
  target_link_libraries(${libname} PUBLIC lammps_interface)
  target_include_directories(
    ${libname}
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${LAMMPS_SOURCE_ROOT}/src/PLUGIN ${LAMMPS_SOURCE_ROOT}/src/KSPACE
            ${LAMMPS_SOURCE_ROOT}/src)
  if(LAMMPS_VERSION_NUMBER GREATER 20210831)
    target_include_directories(
      ${libname} PRIVATE ${LAMMPS_SOURCE_ROOT}/src/EXTRA-FIX) # for ttm
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL Darwin)
    set_target_properties(${libname} PROPERTIES LINK_FLAGS
                                                "-Wl,-undefined,dynamic_lookup")
  else()
    # When installed with the C/C++ interface, LAMMPS opens the plugin through
    # its link in lib/deepmd_lmp, where $ORIGIN names that directory, so
    # $ORIGIN/.. reaches the DeePMD-kit libraries installed beside the plugin.
    set_target_properties(
      ${libname}
      PROPERTIES INSTALL_RPATH "$ORIGIN;$ORIGIN/..;${BACKEND_LIBRARY_PATH}"
                 LINK_FLAGS "-rdynamic")
  endif()
  target_compile_definitions(
    ${libname}
    PRIVATE "LMPPLUGIN" # fix header path
    PRIVATE "LAMMPS_VERSION_NUMBER=${LAMMPS_VERSION_NUMBER}")

  if(CMAKE_TESTING_ENABLED)
    target_link_libraries(${libname} PRIVATE coverage_config)
  endif()

  if(BUILD_PY_IF)
    install(TARGETS ${libname} DESTINATION deepmd/lib/)
  else(BUILD_PY_IF)
    install(TARGETS ${libname} DESTINATION lib/)

    if(${LAMMPS_VERSION_NUMBER} GREATER_EQUAL 20220324)
      set(PLUGINNAME "dpplugin.so")
      install(
        CODE "execute_process( \
        COMMAND ${CMAKE_COMMAND} -E make_directory \
		${CMAKE_INSTALL_PREFIX}/lib/${libname}/   \
        )")
      install(
        CODE "execute_process( \
        COMMAND ${CMAKE_COMMAND} -E create_symlink \
		../${CMAKE_SHARED_MODULE_PREFIX}${libname}${CMAKE_SHARED_MODULE_SUFFIX} \
        ${CMAKE_INSTALL_PREFIX}/lib/${libname}/${PLUGINNAME}   \
        )")
    endif()
  endif(BUILD_PY_IF)

else()
  message(STATUS "disable LAMMPS plugin mode")
endif()
