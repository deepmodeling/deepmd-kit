# Keep TorchConfig's nested Caffe2 and library lookups in the selected package.
# A direct Torch_DIR takes precedence over prefix-based discovery.
if(Torch_DIR)
  file(REAL_PATH "${Torch_DIR}" Torch_DIR)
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
  if(NOT BUILD_PY_IF)
    find_package(Python ${DEEPMD_PYTHON_VERSION} REQUIRED
                 COMPONENTS Interpreter)
  endif()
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
    set(CUDA_TOOLKIT_ROOT_DIR "${DEEPMD_CUDA_ROOT}")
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
set(_torch_search)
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
  # A failed search can leave an empty or NOTFOUND cache entry.
  if(NOT DEFINED CACHE{${_entry}} OR "$CACHE{${_entry}}" MATCHES
                                     "^$|(^|-)NOTFOUND$")
    list(APPEND _torch_search "${_entry}")
  endif()
endforeach()
if(Torch_DIR)
  find_package(Torch REQUIRED CONFIG PATHS "${Torch_DIR}" NO_DEFAULT_PATH)
elseif(Torch_ROOT)
  find_package(Torch REQUIRED CONFIG PATHS "${Torch_ROOT}" NO_DEFAULT_PATH)
else()
  find_package(Torch REQUIRED CONFIG)
endif()
foreach(_entry IN LISTS _torch_search)
  if(DEFINED CACHE{${_entry}})
    set(${_entry} "${${_entry}}")
    unset(${_entry} CACHE)
  endif()
endforeach()
unset(_torch_search)
if(NOT Torch_VERSION MATCHES "^2[.](13|14)[.][0-9]+([+].*)?$")
  message(
    FATAL_ERROR
      "Expected PyTorch 2.13.x or 2.14.x, found ${Torch_VERSION} at ${Torch_DIR}."
  )
endif()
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

# MSVC requires C++20 for the designated initializers and bit-field defaults in
# the PyTorch 2.13 headers. ATen 2.14 requires C++20 on every platform.
if(MSVC OR Torch_VERSION VERSION_GREATER_EQUAL "2.14")
  set(_torch_standard 20)
else()
  set(_torch_standard 17)
endif()
target_compile_features(torch INTERFACE cxx_std_${_torch_standard})

get_target_property(_torch_location torch LOCATION)
get_filename_component(PyTorch_LIBRARY_PATH "${_torch_location}" DIRECTORY)
get_filename_component(_torch_root "${PyTorch_LIBRARY_PATH}" DIRECTORY)
if(Torch_ROOT)
  # TorchConfig and its nested Caffe2 lookup must select the same package.
  file(REAL_PATH "${Torch_ROOT}" _selected_torch)
  file(REAL_PATH "${_torch_root}" _linked_torch)
  if(NOT _selected_torch STREQUAL _linked_torch)
    message(
      FATAL_ERROR
        "Selected Torch at ${_selected_torch}, but linked ${_torch_location}.")
  endif()
endif()

# CPU packages may ship CUDA headers. Only the linked device libraries support
# GPU tensors, independently of the native kernels enabled for the SDK.
set(_torch_has_rocm FALSE)
set(_torch_has_cuda FALSE)
if(TARGET torch_hip)
  set(_torch_has_rocm TRUE)
elseif(TARGET torch_cuda OR TORCH_CUDA_LIBRARIES)
  set(_torch_has_cuda TRUE)
endif()

if(USE_CUDA_TOOLKIT AND _torch_has_rocm)
  message(
    FATAL_ERROR
      "USE_CUDA_TOOLKIT=ON is incompatible with the ROCm PyTorch installation at ${Torch_DIR}. "
      "Select a CUDA or CPU PyTorch build, or configure with USE_ROCM_TOOLKIT=ON."
  )
elseif(USE_ROCM_TOOLKIT AND _torch_has_cuda)
  message(
    FATAL_ERROR
      "USE_ROCM_TOOLKIT=ON is incompatible with the CUDA PyTorch installation at ${Torch_DIR}. "
      "Select a ROCm or CPU PyTorch build, or configure with USE_CUDA_TOOLKIT=ON."
  )
endif()

set(DEEPMD_PT_DEVICE cpu)
set(DEEPMD_PT_CUDA FALSE)
set(_torch_cuda_version "")
if(USE_CUDA_TOOLKIT AND _torch_has_cuda)
  set(_torch_cuda_major "")
  if(EXISTS "${_torch_root}/version.py")
    file(READ "${_torch_root}/version.py" _torch_version_text)
    if(_torch_version_text
       MATCHES
       "(^|[\r\n])cuda[ \t]*(:[^\r\n=]*)?=[ \t]*['\"]([0-9]+[.][0-9]+([.][0-9]+)?)['\"]"
    )
      set(_torch_cuda_version "${CMAKE_MATCH_3}")
      string(REGEX MATCH "^([0-9]+)" _torch_cuda_major "${_torch_cuda_version}")
    endif()
  elseif(EXISTS "${_torch_root}/build-version")
    file(READ "${_torch_root}/build-version" _torch_version_text)
    if(_torch_version_text MATCHES "[+]cu([0-9]+)([0-9])([^0-9]|$)")
      set(_torch_cuda_major "${CMAKE_MATCH_1}")
      set(_torch_cuda_version "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
    endif()
  endif()
  string(REGEX MATCH "^([0-9]+)" _toolkit_cuda_major "${CUDAToolkit_VERSION}")
  if(_torch_cuda_major AND NOT _torch_cuda_major STREQUAL _toolkit_cuda_major)
    message(
      FATAL_ERROR
        "CUDA toolkit ${CUDAToolkit_VERSION} does not match PyTorch CUDA ${_torch_cuda_version} at ${Torch_DIR}. "
        "Select a CUDA ${_torch_cuda_major}.x toolkit matching PyTorch, or select a matching PyTorch installation."
    )
  endif()

  set(DEEPMD_PT_DEVICE cuda)
  set(DEEPMD_PT_CUDA TRUE)
  target_compile_definitions(torch INTERFACE DEEPMD_TORCH_HAS_CUDA)

  target_compile_features(torch INTERFACE cuda_std_${_torch_standard})
elseif(USE_ROCM_TOOLKIT AND _torch_has_rocm)
  set(DEEPMD_PT_DEVICE rocm)
  target_compile_definitions(torch INTERFACE DEEPMD_TORCH_HAS_ROCM)
endif()

if(DEEPMD_PT_CUDA)
  if(_torch_cuda_version)
    message(
      STATUS
        "DeePMD PyTorch operators: cuda (CUDAToolkit ${CUDAToolkit_VERSION}, PyTorch CUDA ${_torch_cuda_version})"
    )
  else()
    message(
      STATUS
        "DeePMD PyTorch operators: cuda (CUDAToolkit ${CUDAToolkit_VERSION})")
  endif()
elseif(DEEPMD_PT_DEVICE STREQUAL "rocm")
  message(STATUS "DeePMD PyTorch operators: rocm")
elseif(USE_CUDA_TOOLKIT OR USE_ROCM_TOOLKIT)
  message(
    STATUS
      "DeePMD PyTorch operators: cpu (core ${DP_VARIANT} kernels enabled; PyTorch at ${Torch_DIR} has no ${DP_VARIANT} libraries)"
  )
else()
  message(STATUS "DeePMD PyTorch operators: cpu")
endif()
unset(_torch_root)
unset(_torch_has_rocm)
unset(_torch_has_cuda)
unset(_torch_cuda_version)
unset(_torch_cuda_major)
unset(_torch_version_text)
unset(_toolkit_cuda_major)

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

# Linux wheels use the C++11 ABI even when TORCH_CXX_FLAGS omits the flag.
if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=([01])")
  set(_torch_abi ${CMAKE_MATCH_1})
elseif(UNIX AND NOT APPLE)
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

if((USE_PT_PYTHON_LIBS OR BUILD_PY_IF)
   AND IS_DIRECTORY "${PyTorch_LIBRARY_PATH}/../../torch.libs")
  target_link_directories(torch INTERFACE
                          "${PyTorch_LIBRARY_PATH}/../../torch.libs")
endif()
unset(_torch_location)
unset(_torch_standard)
