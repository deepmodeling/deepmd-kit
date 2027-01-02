add_executable(test_ipi_sockets test_sockets.cpp)
target_include_directories(test_ipi_sockets PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_features(test_ipi_sockets PRIVATE cxx_std_17)
add_test(NAME test_ipi_sockets COMMAND test_ipi_sockets)
