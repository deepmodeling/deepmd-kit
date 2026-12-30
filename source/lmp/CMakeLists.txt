include(lammps.cmake)
include(plugin/host.cmake)
if(LAMMPS_VERSION AND NOT lmp_installed)
  include(FetchContent)
  FetchContent_Declare(
    lammps_download
    GIT_REPOSITORY https://github.com/lammps/lammps
    GIT_TAG ${LAMMPS_VERSION})
  FetchContent_MakeAvailable(lammps_download)
  set(LAMMPS_SOURCE_ROOT "${lammps_download_SOURCE_DIR}")
endif()
if(LAMMPS_SOURCE_ROOT AND NOT lmp_installed)
  set(lmp_src "${LAMMPS_SOURCE_ROOT}/src")
endif()
if(DEEPMD_LAMMPS_RESIDENT AND NOT lmp_src)
  message(
    FATAL_ERROR
      "DEEPMD_LAMMPS_RESIDENT requires a LAMMPS plugin build. Set LAMMPS_DIR or LAMMPS_SOURCE_ROOT."
  )
endif()
if(lmp_src)
  deepmd_lammps_version("${lmp_src}/version.h" LAMMPS_VERSION_NUMBER)
  message(
    STATUS "LAMMPS plugin for version ${LAMMPS_VERSION_NUMBER} at ${lmp_src}")
  add_subdirectory(plugin)

  # The slab reader uses the host JSON header and no Kokkos runtime.
  if(BUILD_TESTING
     AND TARGET deepmd_backend_ptexpt
     AND EXISTS "${lmp_src}/json.h")
    deepmd_add_native_test(runUnitTests_lmp runUnitTest_lmp
                           tests/test_pt2_metadata.cc pt2_metadata.cpp)
    target_compile_features(runUnitTests_lmp PRIVATE cxx_std_17)
    target_compile_definitions(runUnitTests_lmp PRIVATE LMP_KOKKOS)
    target_include_directories(runUnitTests_lmp PRIVATE "${lmp_src}")
    target_link_libraries(runUnitTests_lmp PRIVATE "${TORCH_LIBRARIES}")
  endif()
endif()

# The traditional make package is staged only on explicit request.
set(package_dir "${CMAKE_BINARY_DIR}/USER-DEEPMD")
set(lmp_paths ${BACKEND_LIBRARY_PATH})
if(DEEPMD_C_ROOT)
  set(lmp_include "${DEEPMD_INCLUDE_C_DIR}")
else()
  set(lmp_include "@sdk_prefix@/include")
  if(TENSORFLOW_LINK_LIBPYTHON)
    list(APPEND lmp_paths ${Python_LIBRARY_DIRS})
  endif()
  deepmd_delivery_paths(lmp_paths ${lmp_paths})
  list(PREPEND lmp_paths "@sdk_prefix@/lib")
endif()
list(JOIN lmp_paths " -L" lmp_link_path)
list(JOIN lmp_paths " -Wl,-rpath=" lmp_rpath)
if(DP_USING_C_API)
  set(lmp_library "${LIB_DEEPMD_C}")
else()
  set(lmp_library "${LIB_DEEPMD_CC}")
  set(lmp_flags "-DDP_USE_CXX_API -D_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}")
  if(CMAKE_CXX_STANDARD GREATER 17)
    string(APPEND lmp_flags " -std=c++${CMAKE_CXX_STANDARD}")
  endif()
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
configure_file(deepmd_version.h.in deepmd_version.h @ONLY)
file(GLOB lmp_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.h")
add_custom_target(
  lammps
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${package_dir}"
  COMMAND "${CMAKE_COMMAND}" "-Doutput=${package_dir}/deepmd_citations.h" -P
          "${CMAKE_CURRENT_SOURCE_DIR}/citations.cmake"
  COMMAND
    "${CMAKE_COMMAND}" -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/json.hpp"
    "${package_dir}/deepmd_json.h"
  COMMAND
    "${CMAKE_COMMAND}" -E copy_if_different ${DEEPMD_LMP_SOURCES}
    ${DEEPMD_LMP_KOKKOS_SOURCES} ${lmp_headers}
    "${CMAKE_CURRENT_SOURCE_DIR}/Install.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/lmp_version.sh"
    "${CMAKE_CURRENT_SOURCE_DIR}/lammps.cmake" "${lmp_env}"
    "${CMAKE_CURRENT_BINARY_DIR}/deepmd_version.h" "${package_dir}"
  VERBATIM)
