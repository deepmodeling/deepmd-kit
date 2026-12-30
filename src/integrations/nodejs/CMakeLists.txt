find_package(SWIG REQUIRED COMPONENTS javascript)
include(UseSWIG)

set(node_package_dir "${CMAKE_CURRENT_BINARY_DIR}/package")
set_source_files_properties(deepmd.i PROPERTIES CPLUSPLUS ON
                                                USE_SWIG_DEPENDENCIES ON)
swig_add_library(
  deepmd_nodejs
  TYPE MODULE
  LANGUAGE javascript OUTFILE_DIR "${node_package_dir}"
  SOURCES deepmd.i)
deepmd_target_defaults(deepmd_nodejs)
target_compile_features(deepmd_nodejs PRIVATE cxx_std_11)
# SWIG emits Node's module registration only for extension builds.
target_compile_definitions(deepmd_nodejs PRIVATE BUILDING_NODE_EXTENSION)
target_link_libraries(deepmd_nodejs PRIVATE ${LIB_DEEPMD_C})
target_include_directories(deepmd_nodejs SYSTEM PRIVATE ${NODEJS_INCLUDE_DIRS})
set_target_properties(
  deepmd_nodejs
  PROPERTIES PREFIX ""
             OUTPUT_NAME "deepmd-kit"
             SUFFIX ".node"
             LIBRARY_OUTPUT_DIRECTORY "$<1:${node_package_dir}/build/Release>"
             SWIG_COMPILE_OPTIONS -node
             SWIG_USE_TARGET_INCLUDE_DIRECTORIES TRUE)
if(APPLE)
  target_link_options(deepmd_nodejs PRIVATE "LINKER:-undefined,dynamic_lookup")
endif()

foreach(file IN ITEMS package.json index.js README.md prepublish.py)
  configure_file("${file}" "${node_package_dir}/${file}" COPYONLY)
endforeach()

# Run python package/prepublish.py <version> to stage the npm release in
# release/. Its C library is unpacked inside the installed module.
set(node_includes "./libdeepmd_c/include")
set(node_library
    "<(module_root_dir)/libdeepmd_c/lib/${CMAKE_SHARED_LIBRARY_PREFIX}${LIB_DEEPMD_C}${CMAKE_SHARED_LIBRARY_SUFFIX}"
)
set(node_libdir "'$$ORIGIN'/../../libdeepmd_c/lib")
configure_file(binding.gyp.in "${node_package_dir}/binding.gyp.pack" @ONLY)

# Local packages link the imported C target or the selected install prefix.
set(node_binding
    "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/binding-$<CONFIG>.cmake")
if(DEEPMD_INSTALL_SDK AND NOT DEEPMD_C_ROOT)
  set(node_includes "\${CMAKE_INSTALL_PREFIX}/include")
  set(node_library
      "\${CMAKE_INSTALL_PREFIX}/lib/$<TARGET_FILE_NAME:${LIB_DEEPMD_C}>")
  install(SCRIPT "${node_binding}" ${DEEPMD_SDK_COMPONENT})
else()
  set(node_includes
      "$<TARGET_PROPERTY:${LIB_DEEPMD_C},INTERFACE_INCLUDE_DIRECTORIES>")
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
