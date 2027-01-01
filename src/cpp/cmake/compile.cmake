# SPDX-License-Identifier: LGPL-3.0-or-later

# Assertions in framework headers and generated kernels carry __FILE__ into
# installed binaries. NVCC invokes the host preprocessor for both passes.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-ffile-prefix-map=a=b" supports_prefix_map)
foreach(target IN ITEMS deepmd deepmd_torch)
  set_target_properties(
    ${target}
    PROPERTIES POSITION_INDEPENDENT_CODE ON
               CXX_VISIBILITY_PRESET hidden
               CUDA_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN ON)
  target_compile_definitions(${target} PRIVATE DEEPMD_BUILDING_LIBRARY)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(${target}
                               PRIVATE _GLIBCXX_USE_CXX11_ABI=${torch_abi})
  endif()
  if(supports_prefix_map)
    foreach(root IN ITEMS "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}"
                          "${torch_root}" ${CUDAToolkit_INCLUDE_DIRS})
      set(map "-ffile-prefix-map=${root}=.")
      target_compile_options(
        ${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${map}>"
                          "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${map}>")
    endforeach()
  endif()
  if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endforeach()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(exports "${CMAKE_CURRENT_SOURCE_DIR}/api/exports.map")
  target_link_options(deepmd PRIVATE "LINKER:--version-script=${exports}"
                      "LINKER:--build-id=sha1" "LINKER:--no-undefined")
  set_property(
    TARGET deepmd
    APPEND
    PROPERTY LINK_DEPENDS "${exports}")
endif()
if(DEEPMD_NATIVE STREQUAL "nv")
  target_include_directories(deepmd_torch SYSTEM PRIVATE "${cccl_include}")
  target_compile_options(
    deepmd_torch
    PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>"
  )
  target_compile_features(deepmd PRIVATE cuda_std_17)
  target_compile_features(deepmd_torch PRIVATE cuda_std_${torch_standard})
  target_compile_definitions(deepmd PRIVATE DEEPMD_USE_CUDA)
  target_compile_definitions(deepmd_torch PRIVATE DEEPMD_USE_CUDA
                                                  DEEPMD_TORCH_HAS_CUDA)
  target_link_libraries(deepmd PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt
                                       CUDA::cufft)
  set_target_properties(deepmd deepmd_torch PROPERTIES CUDA_RUNTIME_LIBRARY
                                                       Shared)
endif()
