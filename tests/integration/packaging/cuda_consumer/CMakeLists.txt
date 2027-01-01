cmake_minimum_required(VERSION 3.25.2)
project(deepmd_cuda_consumer LANGUAGES CXX)

find_package(DeePMD REQUIRED CONFIG)
find_package(CUDAToolkit REQUIRED)
add_executable(deepmd_cuda_consumer main.cpp)
target_compile_features(deepmd_cuda_consumer PRIVATE cxx_std_17)
target_link_libraries(deepmd_cuda_consumer PRIVATE DeePMD::c CUDA::cudart)
