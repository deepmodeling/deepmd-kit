# SPDX-License-Identifier: LGPL-3.0-or-later

option(
  DEEPMD_CUDA_PORTABLE_PTX
  "Embed a lowest-supported PTX fallback in the PyTorch CUDA operator library"
  ON)

add_library(deepmd_op_pt MODULE tabulation/ops.cc
                                workspace/cpu/allocator_policy.cc)
deepmd_target_defaults(deepmd_op_pt OPENMP MPI)
target_include_directories(
  deepmd_op_pt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
                       "${DEEPMD_CPP_SOURCE_DIR}/ops/core")
target_link_libraries(deepmd_op_pt PRIVATE ${TORCH_LIBRARIES} ${LIB_DEEPMD})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # A stable SONAME lets the wheel and SDK loaders share a single instance of
  # the operator registrations even when opened with RTLD_LOCAL.
  target_sources(deepmd_op_pt PRIVATE library_identity.cc)
  target_link_options(
    deepmd_op_pt PRIVATE "LINKER:-soname,$<TARGET_FILE_NAME:deepmd_op_pt>"
    "LINKER:--build-id=sha1")
endif()

if(DEEPMD_PT_CUDA)
  option(
    DEEPMD_ENABLE_DPA4_FP64
    "Instantiate float64 DPA4 CUDA training kernels for numerical validation"
    OFF)
  option(DEEPMD_ENABLE_DPA4_ALL_SHAPES
         "Instantiate extended DPA4C CUDA shapes beyond official presets" OFF)

  target_link_libraries(deepmd_op_pt PRIVATE CUDA::cublas CUDA::cublasLt
                                             CUDA::cufft)
  set_target_properties(
    deepmd_op_pt PROPERTIES CUDA_STANDARD ${DEEPMD_PT_CUDA_STANDARD}
                            CUDA_STANDARD_REQUIRED ON)
  if(DEEPMD_CUDA_PORTABLE_PTX AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES
                                  "^(all|all-major)$")
    if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
      # CMake accepts native only as a standalone architecture. Expand its
      # detected device images before appending the portable PTX target.
      set(_architectures ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
      if(NOT _architectures MATCHES "^[0-9]+(-real)?(;[0-9]+(-real)?)*$")
        message(
          FATAL_ERROR
            "No native CUDA architecture detected. Set CMAKE_CUDA_ARCHITECTURES explicitly to build portable PTX."
        )
      endif()
    elseif(CMAKE_CUDA_ARCHITECTURES)
      set(_architectures ${CMAKE_CUDA_ARCHITECTURES})
    else()
      set(_architectures)
    endif()
    if(CUDAToolkit_VERSION VERSION_LESS "13.0")
      list(APPEND _architectures "70-virtual")
    else()
      list(APPEND _architectures "75-virtual")
    endif()
    list(REMOVE_DUPLICATES _architectures)
    set_property(TARGET deepmd_op_pt PROPERTY CUDA_ARCHITECTURES
                                              ${_architectures})
  endif()

  # Missing explicit instantiations must fail at link time, before dlopen.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(deepmd_op_pt PRIVATE "LINKER:--no-undefined")
    # Multi-architecture CUDA images can exceed the reach of PC-relative host
    # relocations. Only some ELF linkers support augmenting the layout.
    include(CheckLinkerFlag)
    set(_fatbin_script
        "${CMAKE_CURRENT_SOURCE_DIR}/dispatch/gpu/nv/cuda_fatbin.ld")
    check_linker_flag(CXX "LINKER:-T,${_fatbin_script}"
                      DEEPMD_HAS_FATBIN_SCRIPT)
    if(DEEPMD_HAS_FATBIN_SCRIPT)
      target_link_options(deepmd_op_pt PRIVATE "LINKER:-T,${_fatbin_script}")
      set_property(
        TARGET deepmd_op_pt
        APPEND
        PROPERTY LINK_DEPENDS "${_fatbin_script}")
    endif()
  endif()
endif()

# List the longest template instantiations first so independent compilation can
# overlap them with the remaining operators.
if(DEEPMD_PT_CUDA)
  include(dpa4/sources.cmake)
  deepmd_dpa4_so2_sources(fwd)
endif()
include(dpa4c/infer/sources.cmake)
if(DEEPMD_PT_CUDA)
  deepmd_dpa4_so2_sources(bwd)
  deepmd_dpa4_sources()
  target_sources(deepmd_op_pt PRIVATE math/gpu/nv/linear/frozen_weights.cu
                                      workspace/gpu/nv/graph_workspace.cc)
endif()
include(comm/sources.cmake)
include(graph/sources.cmake)
include(fitting/sources.cmake)
include(long_range/sources.cmake)
include(train/sources.cmake)

deepmd_install_runtime(deepmd_op_pt)
