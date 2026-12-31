include(lammps.cmake)
if(NOT LAMMPS_SOURCE_ROOT AND LAMMPS_VERSION)
  include(FetchContent)
  FetchContent_Declare(
    lammps_download
    GIT_REPOSITORY https://github.com/lammps/lammps
    GIT_TAG ${LAMMPS_VERSION}
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(lammps_download)
  set(LAMMPS_SOURCE_ROOT "${lammps_download_SOURCE_DIR}")
endif()
if(LAMMPS_SOURCE_ROOT)
  set(lmp_src "${LAMMPS_SOURCE_ROOT}/src")
  add_subdirectory(plugin)
endif()

# The traditional make package is staged only on explicit request.
set(package_dir "${CMAKE_BINARY_DIR}/USER-DEEPMD")
if(DEEPMD_C_ROOT)
  set(lmp_libdir "${DEEPMD_C_LIBRARY_DIR}")
  set(lmp_include "${DEEPMD_INCLUDE_C_DIR}")
else()
  set(lmp_include "@sdk_prefix@/include")
  set(lmp_libdir "@sdk_prefix@/lib")
endif()
set(lmp_cxx_standard 17)
if(CMAKE_CXX_STANDARD GREATER 17)
  set(lmp_cxx_standard "${CMAKE_CXX_STANDARD}")
endif()
set(lmp_flags "-std=c++${lmp_cxx_standard}")
if(DP_USING_C_API)
  set(lmp_library "${LIB_DEEPMD_C}")
else()
  set(lmp_library "${LIB_DEEPMD_CC}")
  string(PREPEND lmp_flags
         "-DDP_USE_CXX_API -D_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI} ")
endif()

if(NOT APPLE)
  set(lmp_link_flags "-Wl,--no-as-needed ")
endif()

# The wheel's staging prefix is unrelated to the SDK. Resolve the prefix at SDK
# installation and retain it across editable rebuilds.
set(lmp_env "${CMAKE_CURRENT_BINARY_DIR}/env.sh")
configure_file(env.sh.in "${lmp_env}.in" @ONLY)
if(DEEPMD_INSTALL_SDK AND NOT DEEPMD_C_ROOT)
  set(prefix_file "${CMAKE_CURRENT_BINARY_DIR}/sdk-prefix")
  install(
    CODE "
    set(sdk_prefix \"\${CMAKE_INSTALL_PREFIX}\")
    file(WRITE \"${prefix_file}\" \"\${sdk_prefix}\")
    configure_file(\"${lmp_env}.in\" \"${lmp_env}\" @ONLY)
    if(EXISTS \"${package_dir}/env.sh\")
      file(COPY_FILE \"${lmp_env}\" \"${package_dir}/env.sh\" ONLY_IF_DIFFERENT)
    endif()
    "
    ${DEEPMD_SDK_COMPONENT})
endif()
if(DEFINED prefix_file AND EXISTS "${prefix_file}")
  file(READ "${prefix_file}" sdk_prefix)
elseif(NOT BUILD_PY_IF)
  set(sdk_prefix "${CMAKE_INSTALL_PREFIX}")
endif()
if(BUILD_PY_IF AND NOT DEFINED sdk_prefix)
  file(
    CONFIGURE OUTPUT "${lmp_env}" CONTENT
    "echo 'Install the DeePMD SDK before enabling USER-DEEPMD.' >&2\nreturn 1\n"
  )
else()
  configure_file("${lmp_env}.in" "${lmp_env}" @ONLY)
endif()
# LAMMPS Make installs package files in a single source directory.
file(GLOB lmp_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
     "${CMAKE_CURRENT_SOURCE_DIR}/kokkos/*.h")
add_custom_target(
  lammps
  COMMAND "${CMAKE_COMMAND}" -E remove_directory "${package_dir}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${package_dir}"
  COMMAND
    "${CMAKE_COMMAND}" -E copy ${DEEPMD_LMP_SOURCES}
    ${DEEPMD_LMP_KOKKOS_SOURCES} ${lmp_headers}
    "${CMAKE_CURRENT_SOURCE_DIR}/Install.sh" "${lmp_env}"
    "${CMAKE_CURRENT_BINARY_DIR}/deepmd_version.h" "${DEEPMD_LMP_CITATIONS}"
    "${package_dir}"
  VERBATIM)
add_dependencies(lammps deepmd_lmp_citations)
