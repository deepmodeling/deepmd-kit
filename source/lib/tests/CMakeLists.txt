file(GLOB test_sources CONFIGURE_DEPENDS test_*.cc)
deepmd_add_native_test(runUnitTests_lib runUnitTests_lib ${test_sources})
target_link_libraries(runUnitTests_lib PRIVATE ${LIB_DEEPMD})
