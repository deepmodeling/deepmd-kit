# Keep TorchConfig's nested Caffe2 and library lookups in the selected package.
# A direct Torch_DIR takes precedence over prefix-based discovery.
if(Torch_DIR AND EXISTS "${Torch_DIR}/../Caffe2/Caffe2Config.cmake")
  get_filename_component(Torch_ROOT "${Torch_DIR}/../../.." ABSOLUTE)
elseif(PYTORCH_ROOT AND NOT Torch_ROOT)
  set(Torch_ROOT "${PYTORCH_ROOT}")
elseif(
  BUILD_CPP_IF
  AND USE_PT_PYTHON_LIBS
  AND NOT CMAKE_CROSSCOMPILING
  AND NOT SKBUILD
  AND NOT Torch_DIR
  AND NOT Torch_ROOT)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND
      "${Python_EXECUTABLE}" -c
      "from importlib.util import find_spec; p = find_spec('torch'); print(p.submodule_search_locations[0] if p else '')"
    OUTPUT_VARIABLE Torch_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  if(NOT Torch_ROOT)
    message(FATAL_ERROR "Cannot locate PyTorch with ${Python_EXECUTABLE}.")
  endif()
endif()

# Caffe2 uses FindCUDA before FindCUDAToolkit. Keep the legacy lookup on the
# selected toolkit and preserve an explicitly supplied equivalent root.
if(CUDAToolkit_FOUND AND EXISTS "${CUDAToolkit_NVCC_EXECUTABLE}")
  if(CUDA_TOOLKIT_ROOT_DIR)
    _deepmd_check_cuda_path(toolkit "${DEEPMD_CUDA_ROOT}"
                            "${CUDA_TOOLKIT_ROOT_DIR}")
  else()
    set(CUDA_TOOLKIT_ROOT_DIR "${_toolkit}")
  endif()
elseif(
  DEEPMD_BYPASS_TORCH_CUDA_CHECK
  AND NOT USE_CUDA_TOOLKIT
  AND NOT TARGET torch::cudart)
  # Caffe2 checks this target before probing CUDA for a host-only build.
  message(STATUS "Skipping CUDA discovery for host-only PyTorch operators")
  add_library(torch::cudart INTERFACE IMPORTED)
endif()

# A CUDA-enabled Torch package can run a device probe even in a host-only build.
# Its probe uses nvcc defaults and needs no architecture flags.
if(NOT USE_CUDA_TOOLKIT
   AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES
   AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES OFF)
endif()

# Caffe2 replaces CMake architectures with -gencode flags. Forward explicit SMs
# for headless builds unless Torch has its own list.
if(USE_CUDA_TOOLKIT)
  set(_cuda_flags "${CMAKE_CUDA_FLAGS}")
  if(NOT DEFINED TORCH_CUDA_ARCH_LIST AND NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST})
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "^[0-9]+(-real)?(;[0-9]+(-real)?)*$")
      string(REGEX REPLACE "([0-9]+)([0-9])(-real)?" "\\1.\\2"
                           TORCH_CUDA_ARCH_LIST "${CMAKE_CUDA_ARCHITECTURES}")
    elseif(NOT DEFINED DEEPMD_DEFAULT_CUDA_ARCHITECTURES)
      # CMake supports virtual-only and symbolic targets without translation.
      set(_cmake_architectures "${CMAKE_CUDA_ARCHITECTURES}")
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9"
           AND CUDAToolkit_VERSION VERSION_LESS "13.0")
      # CUDA 12.9 CCCL rejects -arch=all. Include the native Turing, GA10x and
      # Ada images omitted by all-major.
      set(TORCH_CUDA_ARCH_LIST "5.0;6.0;7.0;7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX")
    endif()
  endif()
elseif(USE_ROCM_TOOLKIT)
  # Caffe2 reads HIP settings from the configure process environment. Use the
  # same compiler directory and target images as the native kernels.
  get_filename_component(_hip_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
  set(ENV{HIP_CLANG_PATH} "${_hip_bin}")
  set(ENV{ROCM_PATH} "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  if(CMAKE_HIP_ARCHITECTURES)
    set(ENV{PYTORCH_ROCM_ARCH} "${CMAKE_HIP_ARCHITECTURES}")
  endif()
endif()

# TorchConfig caches library paths independently of Torch_DIR and can probe GPU
# architectures even for host-only builds. Keep explicit cache entries and limit
# automatic results to the current configuration.
get_cmake_property(_cache_before_torch CACHE_VARIABLES)
find_package(Torch REQUIRED CONFIG)
# The wheel dependency and the linked Torch libraries must share a release.
# VERSION_EQUAL compares numeric components independently of local build tags.
if(DEEPMD_TORCH_VERSION AND NOT Torch_VERSION VERSION_EQUAL
                            DEEPMD_TORCH_VERSION)
  message(
    FATAL_ERROR
      "Wheel metadata requires PyTorch ${DEEPMD_TORCH_VERSION}, but ${Torch_DIR} provides ${Torch_VERSION}. Select the same Torch installation for packaging and compilation."
  )
endif()
if(CMAKE_CUDA_COMPILER_LOADED AND NOT USE_CUDA_TOOLKIT)
  _deepmd_record_cuda_compiler()
endif()
foreach(
  _entry IN
  ITEMS Torch_DIR
        Caffe2_DIR
        TORCH_LIBRARY
        c10_LIBRARY
        C10_CUDA_LIBRARY
        CAFFE2_NVRTC_LIBRARY
        kineto_LIBRARY
        CUDA_NVRTC_LIB
        CUDA_GPU_DETECT_OUTPUT
        CMAKE_CUDA_ARCHITECTURES)
  if(DEFINED CACHE{${_entry}} AND NOT _entry IN_LIST _cache_before_torch)
    set(${_entry} "${${_entry}}")
    unset(${_entry} CACHE)
  endif()
endforeach()
unset(_cache_before_torch)

if(Torch_VERSION VERSION_GREATER_EQUAL "2.14.0")
  set(_torch_standard 20)
else()
  set(_torch_standard 17)
endif()
target_compile_features(torch INTERFACE cxx_std_${_torch_standard})

# CPU packages may ship CUDA headers. Only the linked device libraries support
# CUDA tensors, independently of the native kernels enabled for the SDK.
set(DEEPMD_PT_CUDA FALSE)
if(USE_CUDA_TOOLKIT
   AND NOT TARGET torch_hip
   AND (TARGET torch_cuda OR TORCH_CUDA_LIBRARIES))
  set(DEEPMD_PT_CUDA TRUE)
  target_compile_definitions(torch INTERFACE DEEPMD_TORCH_HAS_CUDA)

  set(DEEPMD_PT_CUDA_STANDARD ${CMAKE_CUDA_STANDARD})
  set_if_higher(DEEPMD_PT_CUDA_STANDARD ${_torch_standard})
elseif(USE_ROCM_TOOLKIT AND TARGET torch_hip)
  target_compile_definitions(torch INTERFACE DEEPMD_TORCH_HAS_ROCM)
endif()
unset(_torch_standard)

# Caffe2 appends its compile flags globally. Only the device architecture is
# common to the framework-independent kernels and the Torch operators.
if(DEEPMD_PT_CUDA AND NVCC_FLAGS_EXTRA)
  set(_torch_options ${CUDA_NVCC_FLAGS})
  list(REMOVE_ITEM _torch_options ${NVCC_FLAGS_EXTRA})
  list(JOIN _torch_options " " _torch_flags)
  target_compile_options(
    torch INTERFACE "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:${_torch_flags}>")

  if(DEFINED _cmake_architectures)
    set(CMAKE_CUDA_ARCHITECTURES "${_cmake_architectures}")
    set(CMAKE_CUDA_FLAGS "${_cuda_flags}")
  else()
    if(DEFINED DEEPMD_DEFAULT_CUDA_ARCHITECTURES
       AND NOT DEFINED TORCH_CUDA_ARCH_LIST
       AND NOT CUDA_GPU_DETECT_OUTPUT
       AND CUDA_COMMON_GPU_ARCHITECTURES
       AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
      # Caffe2 falls back to its common architecture list on headless hosts.
      # CUDA 13 no longer accepts pre-Turing targets for offline compilation.
      set(_torch_architectures ${CUDA_COMMON_GPU_ARCHITECTURES})
      list(FILTER _torch_architectures EXCLUDE REGEX "^([0-6]\\.|7\\.[0-4])")
      cuda_select_nvcc_arch_flags(NVCC_FLAGS_EXTRA ${_torch_architectures})
    endif()
    list(JOIN NVCC_FLAGS_EXTRA " " _arch_flags)
    set(CMAKE_CUDA_FLAGS "${_cuda_flags} ${_arch_flags}")
  endif()
endif()

# Linux wheels from PyTorch 2.8 onward use the C++11 ABI without exporting the
# flag in TORCH_CXX_FLAGS. The core and its consumers must share this ABI.
if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=([01])")
  set(_torch_abi ${CMAKE_MATCH_1})
elseif(
  UNIX
  AND NOT APPLE
  AND Torch_VERSION VERSION_GREATER_EQUAL "2.8.0")
  set(_torch_abi 1)
elseif(DEFINED OP_CXX_ABI)
  set(_torch_abi ${OP_CXX_ABI})
else()
  set(_torch_abi 0)
endif()
if(DEFINED OP_CXX_ABI AND NOT OP_CXX_ABI EQUAL _torch_abi)
  message(
    FATAL_ERROR
      "PyTorch CXX11 ABI ${_torch_abi} differs from the requested core ABI ${OP_CXX_ABI}"
  )
endif()
set(OP_CXX_ABI ${_torch_abi})
message(STATUS "PyTorch CXX11 ABI: ${OP_CXX_ABI}")

get_target_property(_torch_location torch LOCATION)
get_filename_component(PyTorch_LIBRARY_PATH "${_torch_location}" DIRECTORY)
if((USE_PT_PYTHON_LIBS OR BUILD_PY_IF)
   AND IS_DIRECTORY "${PyTorch_LIBRARY_PATH}/../../torch.libs")
  target_link_directories(torch INTERFACE
                          "${PyTorch_LIBRARY_PATH}/../../torch.libs")
endif()
