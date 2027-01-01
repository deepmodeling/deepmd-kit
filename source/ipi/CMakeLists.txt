add_library(${LIB_DEEPMD_IPI} SHARED src/Convert.cc src/XyzFileManager.cc
                                     src/sockets.c)
deepmd_target_defaults(${LIB_DEEPMD_IPI})
target_compile_features(${LIB_DEEPMD_IPI} PUBLIC cxx_std_11)
target_include_directories(${LIB_DEEPMD_IPI} PUBLIC include)

add_executable(dp_ipi driver.cc)
deepmd_target_defaults(dp_ipi)
target_include_directories(dp_ipi PRIVATE ../3rdparty)
target_link_libraries(dp_ipi PRIVATE ${LIB_DEEPMD_IPI})
if(DP_USING_C_API)
  target_link_libraries(dp_ipi PRIVATE ${LIB_DEEPMD_C})
else()
  target_link_libraries(dp_ipi PRIVATE ${LIB_DEEPMD_CC})
  target_compile_definitions(dp_ipi PRIVATE DP_USE_CXX_API)
  # The driver exchanges C++ strings with the i-PI library. Only the C++
  # interface requires both targets to use the core library's ABI.
  target_compile_definitions(
    ${LIB_DEEPMD_IPI}
    PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}>")
endif()

if(APPLE)
  deepmd_set_client_rpath(dp_ipi "@loader_path/../lib")
else()
  deepmd_set_client_rpath(dp_ipi "$ORIGIN/../lib")
endif()

if(BUILD_TESTING)
  # These protocol primitives need deterministic short-write injection, which an
  # end-to-end socket test cannot reliably request from the operating system.
  add_executable(test_ipi_sockets tests/test_sockets.c)
  deepmd_target_defaults(test_ipi_sockets)
  target_include_directories(test_ipi_sockets PRIVATE src)
  target_link_libraries(test_ipi_sockets PRIVATE ${LIB_DEEPMD_IPI})
  add_test(NAME test_ipi_sockets COMMAND test_ipi_sockets)
endif()

if(BUILD_PY_IF AND ENABLE_IPI)
  install(
    TARGETS dp_ipi ${LIB_DEEPMD_IPI}
    DESTINATION deepmd/lib
    COMPONENT python)
endif()
if(DEEPMD_INSTALL_SDK)
  install(
    TARGETS ${LIB_DEEPMD_IPI}
    DESTINATION lib
    ${DEEPMD_SDK_COMPONENT})
  install(
    TARGETS dp_ipi
    DESTINATION bin
    ${DEEPMD_SDK_COMPONENT})
endif()
