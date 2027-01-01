cmake_minimum_required(VERSION 3.25.2)
project(infer_water LANGUAGES C)

find_package(DeePMD CONFIG REQUIRED)

add_executable(infer_water_c infer_water.c)
target_compile_features(infer_water_c PRIVATE c_std_99)
target_link_libraries(infer_water_c PRIVATE DeePMD::c)

include(CheckLanguage)
check_language(CXX)
if(CMAKE_CXX_COMPILER)
  enable_language(CXX)
  foreach(client IN ITEMS infer_water_hpp infer_water_nlist)
    add_executable(${client} ${client}.cpp)
    target_compile_features(${client} PRIVATE cxx_std_17)
    target_link_libraries(${client} PRIVATE DeePMD::c)
  endforeach()
endif()
