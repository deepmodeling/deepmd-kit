set(gpu_sources
    coord.cu
    gelu.cu
    neighbor_list.cu
    prod_env_mat.cu
    prod_force.cu
    prod_force_grad.cu
    prod_virial.cu
    prod_virial_grad.cu
    region.cu
    tabulate.cu)

if(USE_CUDA_TOOLKIT)
  add_subdirectory(cudart)
  # CUDA Toolkit 11 and later provide the CUB headers.
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "11")
    include(FetchContent)
    FetchContent_Declare(
      cub_download
      GIT_REPOSITORY https://github.com/NVIDIA/cub
      GIT_TAG b229817e3963fc942c7cc2c61715a6b2b2c49bed
      SOURCE_SUBDIR cub/block)
    FetchContent_MakeAvailable(cub_download)
    set_source_files_properties(
      neighbor_list.cu prod_env_mat.cu PROPERTIES INCLUDE_DIRECTORIES
                                                  "${cub_download_SOURCE_DIR}")
  endif()
elseif(USE_ROCM_TOOLKIT)
  set_source_files_properties(${gpu_sources} PROPERTIES LANGUAGE HIP)
endif()

add_library(${LIB_DEEPMD_GPU} SHARED ${gpu_sources})
deepmd_configure_numerics(${LIB_DEEPMD_GPU})
target_compile_definitions(${LIB_DEEPMD_GPU}
                           PRIVATE CUB_IGNORE_DEPRECATED_CPP_DIALECT)
if(USE_ROCM_TOOLKIT)
  target_link_libraries(${LIB_DEEPMD_GPU} PRIVATE hip::hipcub)
  target_compile_options(${LIB_DEEPMD_GPU} PRIVATE -fno-gpu-rdc)
  if(hip_VERSION VERSION_LESS "3.5.1")
    target_compile_options(${LIB_DEEPMD_GPU} PRIVATE -hc)
  endif()
endif()
