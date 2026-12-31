add_library(${LIB_DEEPMD_IPI} SHARED sockets.c)
deepmd_target_defaults(${LIB_DEEPMD_IPI})
target_include_directories(${LIB_DEEPMD_IPI}
                           PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(dp_ipi driver.cc)
deepmd_target_defaults(dp_ipi)
target_compile_features(dp_ipi PRIVATE cxx_std_11)
target_link_libraries(dp_ipi PRIVATE ${LIB_DEEPMD_IPI} deepmd_json)
if(DP_USING_C_API)
  target_link_libraries(dp_ipi PRIVATE ${LIB_DEEPMD_C})
else()
  target_link_libraries(dp_ipi PRIVATE ${LIB_DEEPMD_CC})
  target_compile_definitions(dp_ipi PRIVATE DP_USE_CXX_API)
endif()

if(APPLE)
  deepmd_set_client_rpath(dp_ipi "@loader_path/../lib")
else()
  deepmd_set_client_rpath(dp_ipi "$ORIGIN/../lib")
endif()

if(BUILD_PY_IF AND ENABLE_IPI)
  install(
    TARGETS dp_ipi ${LIB_DEEPMD_IPI}
    DESTINATION deepmd/lib
    COMPONENT python)
endif()
if(DEEPMD_INSTALL_SDK)
  if(DEEPMD_C_ROOT)
    install(CODE [[if(deepmd_preserve_ipi)
      return()
    endif()]] ${DEEPMD_SDK_COMPONENT})
  endif()
  install(
    TARGETS ${LIB_DEEPMD_IPI}
    DESTINATION lib
    ${DEEPMD_SDK_COMPONENT})
  install(
    TARGETS dp_ipi
    DESTINATION bin
    ${DEEPMD_SDK_COMPONENT})
endif()
