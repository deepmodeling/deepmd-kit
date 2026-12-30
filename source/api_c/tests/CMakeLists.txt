deepmd_add_api_test(runUnitTests_c runUnitTests_c [["deepmd.hpp"]])
target_link_libraries(runUnitTests_c PRIVATE ${LIB_DEEPMD_C})
target_include_directories(runUnitTests_c PRIVATE ../src)
