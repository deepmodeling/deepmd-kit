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

function(deepmd_add_gpu suffix abi)
  set(target "deepmd_op_${DP_VARIANT}${suffix}")
  add_library(${target} SHARED ${gpu_sources})
  deepmd_configure_numerics(${target} ${abi})
  target_compile_definitions(${target}
                             PRIVATE CUB_IGNORE_DEPRECATED_CPP_DIALECT)
  if(USE_ROCM_TOOLKIT)
    target_link_libraries(${target} PRIVATE hip::hipcub)
    target_compile_options(${target} PRIVATE -fno-gpu-rdc)
    if(hip_VERSION VERSION_LESS "3.5.1")
      target_compile_options(${target} PRIVATE -hc)
    endif()
  endif()
endfunction()

deepmd_add_gpu("" ${OP_CXX_ABI})
if(DEEPMD_BUILD_COMPAT_CXXABI)
  deepmd_add_gpu(_compat_cxxabi ${OP_CXX_ABI_COMPAT})
endif()
