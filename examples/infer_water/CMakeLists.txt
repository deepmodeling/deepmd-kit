cmake_minimum_required(VERSION 3.25.2)
project(infer_water)

find_package(DeePMD REQUIRED)

add_executable(infer_water_c infer_water.c)
target_link_libraries(infer_water_c PRIVATE DeePMD::deepmd_c)

add_executable(infer_water_hpp infer_water_hpp.cpp)
target_link_libraries(infer_water_hpp PRIVATE DeePMD::deepmd_c)

add_executable(infer_water_nlist infer_water_nlist.cpp)
target_link_libraries(infer_water_nlist PRIVATE DeePMD::deepmd_c)

# The standalone C package provides the header-only C++ interface.
if(TARGET DeePMD::deepmd_cc)
  add_executable(infer_water_cc infer_water.cpp)
  target_link_libraries(infer_water_cc PRIVATE DeePMD::deepmd_cc)
endif()
