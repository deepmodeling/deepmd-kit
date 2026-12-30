add_library(${LIB_DEEPMD_C} SHARED src/c_api.cc)
target_link_libraries(${LIB_DEEPMD_C} PRIVATE ${LIB_DEEPMD_CC})
target_include_directories(
  ${LIB_DEEPMD_C} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                         $<INSTALL_INTERFACE:include>)
deepmd_target_defaults(${LIB_DEEPMD_C})

if(APPLE)
  set_target_properties(${LIB_DEEPMD_C} PROPERTIES INSTALL_RPATH "@loader_path")
else()
  set_target_properties(${LIB_DEEPMD_C} PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()
deepmd_install_runtime(${LIB_DEEPMD_C} EXPORT)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
