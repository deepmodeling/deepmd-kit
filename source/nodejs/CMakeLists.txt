find_package(SWIG REQUIRED COMPONENTS javascript)
include(UseSWIG)

set(node_package_dir "${CMAKE_CURRENT_BINARY_DIR}/package")
set(node_headers
    "$<TARGET_PROPERTY:${LIB_DEEPMD_C},INTERFACE_INCLUDE_DIRECTORIES>")
set_source_files_properties(../swig/deepmd.i
                            PROPERTIES CPLUSPLUS ON USE_SWIG_DEPENDENCIES ON)
swig_add_library(
  deepmd_nodejs
  TYPE MODULE
  LANGUAGE javascript OUTFILE_DIR "${node_package_dir}"
  SOURCES ../swig/deepmd.i)
deepmd_target_defaults(deepmd_nodejs)
target_compile_features(deepmd_nodejs PRIVATE cxx_std_11)
target_link_libraries(deepmd_nodejs PRIVATE ${LIB_DEEPMD_C})
target_include_directories(deepmd_nodejs SYSTEM PRIVATE ${NODEJS_INCLUDE_DIRS})
set_target_properties(
  deepmd_nodejs
  PROPERTIES PREFIX ""
             SUFFIX ".node"
             SWIG_COMPILE_OPTIONS -node
             SWIG_INCLUDE_DIRECTORIES "${node_headers}")
if(APPLE)
  target_link_options(deepmd_nodejs PRIVATE "LINKER:-undefined,dynamic_lookup")
endif()

# Keep the npm package and its generated files local to this build.
foreach(
  file IN
  ITEMS package.json
        index.js
        README.md
        yarn.lock
        .npmignore
        prepublish.py
        binding.gyp.pack)
  configure_file("${file}" "${node_package_dir}/${file}" COPYONLY)
endforeach()

# The binding script records the selected C target for each configuration.
# Switching between an imported library and the SDK changes its inputs even when
# both modes write to the same npm package.
set(node_binding
    "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/binding-$<CONFIG>.cmake")
if(DEEPMD_INSTALL_SDK AND NOT DEEPMD_C_ROOT)
  set(node_includes "\${CMAKE_INSTALL_PREFIX}/include/deepmd")
  set(node_library
      "\${CMAKE_INSTALL_PREFIX}/lib/$<TARGET_FILE_NAME:${LIB_DEEPMD_C}>")
  install(SCRIPT "${node_binding}" ${DEEPMD_SDK_COMPONENT})
else()
  set(node_includes "${node_headers}")
  set(node_library "$<TARGET_FILE:${LIB_DEEPMD_C}>")
  add_custom_command(
    OUTPUT "${node_package_dir}/binding.gyp"
    COMMAND "${CMAKE_COMMAND}" -P "${node_binding}"
    DEPENDS "${node_binding}" binding.gyp.in
    VERBATIM)
  target_sources(deepmd_nodejs PRIVATE "${node_package_dir}/binding.gyp")
endif()
configure_file(binding.cmake.in binding.cmake @ONLY)
file(
  GENERATE
  OUTPUT "${node_binding}"
  INPUT "${CMAKE_CURRENT_BINARY_DIR}/binding.cmake")
