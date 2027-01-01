cmake_minimum_required(VERSION 3.25.2)
project(deepmd_c_consumer LANGUAGES C)

# Separate consumers may import the same installation more than once.
find_package(DeePMD REQUIRED CONFIG)
find_package(DeePMD REQUIRED CONFIG)
add_executable(deepmd_c_consumer main.c)
target_compile_features(deepmd_c_consumer PRIVATE c_std_99)
target_link_libraries(deepmd_c_consumer PRIVATE DeePMD::c)
