# Compiler and device requirements shared across native targets.
macro(set_if_higher variable minimum)
  if(NOT DEFINED ${variable} OR ${variable} LESS ${minimum})
    set(${variable} ${minimum})
  endif()
endmacro()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(DEEPMD_C_ROOT)
  set_if_higher(CMAKE_CXX_STANDARD 11)
elseif(USE_CUDA_TOOLKIT OR USE_ROCM_TOOLKIT)
  set_if_higher(CMAKE_CXX_STANDARD 17)
else()
  set_if_higher(CMAKE_CXX_STANDARD 14)
endif()

# Torch can enable CUDA even for a host-only DeePMD build. The compiler and
# imported CUDA libraries must refer to one toolkit throughout the build tree.
function(_deepmd_check_cuda_path kind selected requested)
  if(selected AND requested)
    file(REAL_PATH "${requested}" _resolved)
    file(REAL_PATH "${selected}" _selected)
    if(NOT _resolved STREQUAL _selected)
      message(
        FATAL_ERROR
          "CUDA ${kind} changed from '${selected}' to '${_resolved}'. Use cmake --fresh to select a different toolchain."
      )
    endif()
  endif()
endfunction()

function(_deepmd_record_cuda_compiler)
  _deepmd_check_cuda_path(toolkit "${DEEPMD_CUDA_ROOT}"
                          "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
  set(DEEPMD_CUDA_COMPILER
      "${CMAKE_CUDA_COMPILER}"
      CACHE INTERNAL "Selected CUDA compiler")
endfunction()

if(USE_CUDA_TOOLKIT OR (ENABLE_PYTORCH AND NOT DEEPMD_BYPASS_TORCH_CUDA_CHECK))
  if(NOT CUDAToolkit_ROOT AND CUDA_TOOLKIT_ROOT_DIR)
    set(CUDAToolkit_ROOT "${CUDA_TOOLKIT_ROOT_DIR}")
  endif()
  set(_cuda_root "${CUDAToolkit_ROOT}")
  if(NOT _cuda_root)
    set(_cuda_root "$ENV{CUDAToolkit_ROOT}")
  endif()
  _deepmd_check_cuda_path(toolkit "${DEEPMD_CUDA_ROOT}" "${_cuda_root}")
  if(USE_CUDA_TOOLKIT)
    find_package(CUDAToolkit 12 REQUIRED)
  else()
    find_package(CUDAToolkit QUIET)
  endif()
  if(CUDAToolkit_FOUND)
    get_filename_component(_toolkit "${CUDAToolkit_BIN_DIR}" DIRECTORY)
    _deepmd_check_cuda_path(toolkit "${_toolkit}" "${_cuda_root}")
    _deepmd_check_cuda_path(toolkit "${DEEPMD_CUDA_ROOT}" "${_toolkit}")
    file(REAL_PATH "${_toolkit}" _resolved_root)
    set(DEEPMD_CUDA_ROOT
        "${_resolved_root}"
        CACHE INTERNAL "Selected CUDA toolkit root")
    if(CMAKE_CUDA_COMPILER)
      get_filename_component(_compiler "${CMAKE_CUDA_COMPILER}" PROGRAM)
      if(NOT _compiler)
        set(_compiler "${CMAKE_CUDA_COMPILER}")
      endif()
    elseif(DEFINED ENV{CUDACXX})
      get_filename_component(_compiler "$ENV{CUDACXX}" PROGRAM)
    else()
      set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
      set(_compiler "${CMAKE_CUDA_COMPILER}")
    endif()
    if(DEEPMD_CUDA_COMPILER AND _compiler)
      _deepmd_check_cuda_path(compiler "${DEEPMD_CUDA_COMPILER}" "${_compiler}")
      # CMake discards the cache if an equivalent compiler alias differs from
      # the path recorded when the language was enabled.
      if(DEFINED CACHE{CMAKE_CUDA_COMPILER} AND NOT CMAKE_CUDA_COMPILER
                                                STREQUAL DEEPMD_CUDA_COMPILER)
        set(CMAKE_CUDA_COMPILER
            "${DEEPMD_CUDA_COMPILER}"
            CACHE FILEPATH "CUDA compiler" FORCE)
      endif()
    endif()
  endif()
endif()

if(USE_CUDA_TOOLKIT)
  if(NOT CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX})
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
  endif()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
  elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # CCCL in CUDA 12.9 and 13.x rejects the all-architecture CUB build.
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9" AND CUDAToolkit_VERSION
                                                            VERSION_LESS "14")
      set(DEEPMD_DEFAULT_CUDA_ARCHITECTURES all-major)
    else()
      set(DEEPMD_DEFAULT_CUDA_ARCHITECTURES all)
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${DEEPMD_DEFAULT_CUDA_ARCHITECTURES}")
  endif()
  enable_language(CUDA)
  _deepmd_record_cuda_compiler()
  set_if_higher(CMAKE_CUDA_STANDARD 17)
  set(DP_VARIANT cuda)
elseif(USE_ROCM_TOOLKIT)
  if(NOT CMAKE_HIP_COMPILER_ROCM_ROOT)
    if(DEFINED ENV{ROCM_ROOT} AND NOT "$ENV{ROCM_ROOT}" STREQUAL "")
      set(CMAKE_HIP_COMPILER_ROCM_ROOT "$ENV{ROCM_ROOT}")
    elseif(DEFINED ENV{ROCM_PATH})
      set(CMAKE_HIP_COMPILER_ROCM_ROOT "$ENV{ROCM_PATH}")
    endif()
  endif()
  if(CMAKE_HIP_COMPILER_ROCM_ROOT
     AND NOT CMAKE_HIP_COMPILER
     AND NOT DEFINED ENV{HIPCXX})
    find_program(
      CMAKE_HIP_COMPILER clang++
      PATHS "${CMAKE_HIP_COMPILER_ROCM_ROOT}/llvm/bin"
            "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib/llvm/bin"
      NO_DEFAULT_PATH NO_CACHE)
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES AND DEFINED ENV{PYTORCH_ROCM_ARCH})
    string(REPLACE " " ";" CMAKE_HIP_ARCHITECTURES "$ENV{PYTORCH_ROCM_ARCH}")
  endif()
  enable_language(HIP)
  set_if_higher(CMAKE_HIP_STANDARD 17)
  list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  find_package(hip REQUIRED)
  find_package(hipcub REQUIRED)
  set(DP_VARIANT rocm)
endif()

find_package(Threads REQUIRED)
if(NOT DEEPMD_C_ROOT)
  find_package(OpenMP QUIET COMPONENTS CXX)
endif()
