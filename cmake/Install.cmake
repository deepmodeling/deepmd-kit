include(CMakePackageConfigHelpers)

file(STRINGS src/cpp/include/deepmd/c_api.h abi_line
     REGEX "^#define DP_ABI_VERSION ")
string(REGEX MATCH "[0-9]+" abi "${abi_line}")

if(APPLE)
  set(origin "@loader_path")
else()
  set(origin "$ORIGIN")
endif()
set(paths "${origin}/../../torch/lib")
set(architectures)
set(torch_cuda_json null)
set(toolkit_json null)
if(DEEPMD_NATIVE STREQUAL "nv")
  set(architectures "${CMAKE_CUDA_ARCHITECTURES}")
  set(torch_cuda_json "\"${torch_cuda}\"")
  set(toolkit_json "\"${CUDAToolkit_VERSION}\"")
  if(CUDAToolkit_VERSION_MAJOR EQUAL 12)
    foreach(package IN ITEMS cuda_runtime cublas cufft)
      list(APPEND paths "${origin}/../../nvidia/${package}/lib")
    endforeach()
  else()
    list(APPEND paths "${origin}/../../nvidia/cu13/lib")
  endif()
endif()
set_property(TARGET deepmd PROPERTY INSTALL_RPATH "${paths}")

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  string(
    RANDOM
    LENGTH 40
    ALPHABET 0123456789abcdef build_id)
  set_property(
    SOURCE src/cpp/api/c_api.cc TARGET_DIRECTORY deepmd_torch
    APPEND
    PROPERTY COMPILE_DEFINITIONS "DP_BUILD_ID=\"${build_id}\"")
endif()

set(config_dir lib/cmake/DeePMD)
configure_package_config_file(
  cmake/DeePMDConfig.cmake.in "${PROJECT_BINARY_DIR}/DeePMDConfig.cmake"
  INSTALL_DESTINATION "${config_dir}")
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/DeePMDConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)

# Both components identify the same linked image. The SDK is the default
# installation. Wheel builders explicitly select the python component.
configure_file(cmake/Native.cmake.in "${PROJECT_BINARY_DIR}/Native.cmake" @ONLY)
function(install_native component directory data)
  set(options COMPONENT ${component} ${ARGN})
  set(stage "${PROJECT_BINARY_DIR}/${component}-$<CONFIG>")
  file(
    GENERATE
    OUTPUT "${stage}.cmake"
    CONTENT
      "set(library [[$<TARGET_FILE:deepmd>]])
set(stage [[${stage}]])
set(import_library [[$<TARGET_LINKER_FILE_NAME:deepmd>]])
set(sdk_files [[$<TARGET_PROPERTY:deepmd,DEEPMD_SDK_FILES>]])
set(directory [[${directory}]])
set(data [[${data}]])
include([[${PROJECT_BINARY_DIR}/Native.cmake]])
")
  install(SCRIPT "${stage}.cmake" ${options})
  if(component STREQUAL "python")
    install(
      TARGETS deepmd
      LIBRARY DESTINATION "${directory}" ${options}
      RUNTIME DESTINATION "${directory}" ${options})
  else()
    install(
      TARGETS deepmd
      EXPORT DeePMDTargets
      DESTINATION "${directory}"
      ${options})
  endif()
  install(
    FILES "${stage}/native.json"
    DESTINATION "${data}"
    ${options})
endfunction()

install_native(python deepmd/lib deepmd/lib EXCLUDE_FROM_ALL)
install(
  CODE "record_native_files()"
  COMPONENT python
  EXCLUDE_FROM_ALL)
install_native(sdk lib share/deepmd)
# A wheel frontend may remove its extracted sdist before the SDK is installed.
# Retain the public files beside the compiled objects when configuring.
function(install_sdk_files destination)
  foreach(source IN LISTS ARGN)
    get_filename_component(name "${source}" NAME)
    set(output "${PROJECT_BINARY_DIR}/sdk/${destination}/${name}")
    configure_file("${source}" "${output}" COPYONLY)
    set_property(
      TARGET deepmd
      APPEND
      PROPERTY DEEPMD_SDK_FILES "${destination}/${name}")
    install(
      FILES "${output}"
      DESTINATION "${destination}"
      COMPONENT sdk)
  endforeach()
endfunction()
install_sdk_files(include/deepmd src/cpp/include/deepmd/c_api.h
                  src/cpp/include/deepmd/deepmd.hpp)
install_sdk_files(share/deepmd LICENSE src/cpp/third_party/json.LICENSE)
set_property(
  TARGET deepmd
  APPEND
  PROPERTY DEEPMD_SDK_FILES "${config_dir}/DeePMDTargets.cmake"
           "${config_dir}/DeePMDConfig.cmake"
           "${config_dir}/DeePMDConfigVersion.cmake")
install(
  EXPORT DeePMDTargets
  NAMESPACE DeePMD::
  DESTINATION "${config_dir}"
  COMPONENT sdk)
install(
  FILES "${PROJECT_BINARY_DIR}/DeePMDConfig.cmake"
        "${PROJECT_BINARY_DIR}/DeePMDConfigVersion.cmake"
  DESTINATION "${config_dir}"
  COMPONENT sdk)
install(CODE "record_native_files()" COMPONENT sdk)
