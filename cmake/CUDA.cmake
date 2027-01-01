find_package(CUDAToolkit 12 REQUIRED)
if(NOT CUDAToolkit_NVCC_EXECUTABLE)
  message(FATAL_ERROR "The NVIDIA build requires nvcc from the CUDA Toolkit.")
endif()
if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
endif()
if(NOT CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX})
  set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
endif()
enable_language(CUDA)
file(REAL_PATH "${CUDAToolkit_NVCC_EXECUTABLE}" toolkit_nvcc)
file(REAL_PATH "${CMAKE_CUDA_COMPILER}" nvcc)
if(NOT nvcc STREQUAL toolkit_nvcc OR NOT CMAKE_CUDA_COMPILER_VERSION
                                     VERSION_EQUAL CUDAToolkit_VERSION)
  message(
    FATAL_ERROR
      "Expected ${toolkit_nvcc} from CUDA ${CUDAToolkit_VERSION}, got ${nvcc} ${CMAKE_CUDA_COMPILER_VERSION}."
  )
endif()
set(toolkit "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
string(REGEX MATCH "^[0-9]+" torch_cuda_major "${torch_cuda}")
if(NOT torch_cuda_major EQUAL CUDAToolkit_VERSION_MAJOR
   OR (DEEPMD_CUDA_VERSION AND (NOT toolkit STREQUAL DEEPMD_CUDA_VERSION
                                OR NOT torch_cuda STREQUAL DEEPMD_CUDA_VERSION)
      ))
  message(
    FATAL_ERROR
      "Incompatible CUDA versions: Toolkit ${toolkit}, LibTorch ${torch_cuda}, release target '${DEEPMD_CUDA_VERSION}'."
  )
endif()
foreach(name IN ITEMS cudart cublas cublasLt cufft nvrtc)
  if(NOT TARGET CUDA::${name})
    message(
      FATAL_ERROR
        "The selected toolkit lacks the CUDA ${name} development library.")
  endif()
endforeach()
find_path(
  cccl_include cub/cub.cuh
  PATHS ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES cccl
  NO_DEFAULT_PATH NO_CACHE REQUIRED)
try_compile(
  cuda_links SOURCE_FROM_CONTENT
  cuda.cc
  "#include <cuda_runtime.h>
   #include <cublas_v2.h>
   #include <cublasLt.h>
   #include <cufft.h>
   #include <cuda/std/array>
   int main() {
     cuda::std::array<int, 2> versions{};
     cublasHandle_t blas;
     return cudaRuntimeGetVersion(&versions[0]) + cublasCreate(&blas)
          + cublasLtGetVersion() + cufftGetVersion(&versions[1]);
   }"
  CXX_STANDARD
  17
  NO_CACHE
  CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${cccl_include}"
  LINK_LIBRARIES CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cufft
  OUTPUT_VARIABLE cuda_log)
if(NOT cuda_links)
  message(
    FATAL_ERROR "Cannot compile and link against CUDA ${toolkit}.\n${cuda_log}")
endif()

# Caffe2 uses the legacy FindCUDA module and probes nvrtc via Python unless the
# selected toolkit and the library digest are already known.
get_filename_component(CUDA_TOOLKIT_ROOT_DIR "${CUDAToolkit_BIN_DIR}" DIRECTORY)
get_target_property(nvrtc CUDA::nvrtc LOCATION)
file(SHA256 "${nvrtc}" nvrtc_digest)
string(SUBSTRING "${nvrtc_digest}" 0 8 CUDA_NVRTC_SHORTHASH)
if(CMAKE_CUDA_ARCHITECTURES MATCHES
   "^[0-9]+(-(real|virtual))?(;[0-9]+(-(real|virtual))?)*$")
  string(REGEX REPLACE "([0-9]+)([0-9])(-(real|virtual))?" "\\1.\\2"
                       TORCH_CUDA_ARCH_LIST "${CMAKE_CUDA_ARCHITECTURES}")
endif()
