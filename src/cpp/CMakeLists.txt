add_library(deepmd SHARED)
add_library(DeePMD::c ALIAS deepmd)
set_target_properties(deepmd PROPERTIES EXPORT_NAME c)
target_compile_features(deepmd PRIVATE cxx_std_17)
target_include_directories(
  deepmd
  PRIVATE .
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
         "$<INSTALL_INTERFACE:include>")

# Only translation units that include Torch headers need its language standard.
add_library(deepmd_torch OBJECT)
add_subdirectory(ops)
include(cmake/sources.cmake)
target_compile_features(deepmd_torch PRIVATE cxx_std_${torch_standard})
target_link_libraries(deepmd_torch PRIVATE ${TORCH_LIBRARIES})
target_include_directories(deepmd_torch PRIVATE . include third_party)
target_link_libraries(deepmd PRIVATE deepmd_torch)
include(cmake/compile.cmake)
