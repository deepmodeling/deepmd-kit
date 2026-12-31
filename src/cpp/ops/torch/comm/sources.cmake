# SPDX-License-Identifier: LGPL-3.0-or-later

target_sources(deepmd_op_pt PRIVATE comm/mpi.cc comm/border_exchange.cc
                                    comm/border_plan.cc)
if(DEEPMD_PT_CUDA)
  target_sources(deepmd_op_pt PRIVATE comm/gpu/nv/border_exchange.cu)
endif()

# Only the CUDA border transport needs NCCL. A wheel can supply it beside
# PyTorch, so automatic detection follows the selected wheel on each configure.
if(DEEPMD_PT_CUDA AND MPI_FOUND)
  get_filename_component(_wheel_nccl
                         "${PyTorch_LIBRARY_PATH}/../../nvidia/nccl" ABSOLUTE)
  find_path(NCCL_INCLUDE_DIR nccl.h HINTS "${_wheel_nccl}/include" NO_CACHE)
  find_library(
    NCCL_LIBRARY
    NAMES nccl libnccl.so.2
    HINTS "${_wheel_nccl}/lib" NO_CACHE)
  if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
    target_sources(deepmd_op_pt PRIVATE comm/gpu/nv/border_transport.cc)
    set_source_files_properties(
      comm/border_exchange.cc comm/border_plan.cc
      comm/gpu/nv/border_transport.cc
      PROPERTIES COMPILE_DEFINITIONS DEEPMD_HAS_NCCL INCLUDE_DIRECTORIES
                                                     "${NCCL_INCLUDE_DIR}")
    target_link_libraries(deepmd_op_pt PRIVATE "${NCCL_LIBRARY}")
    get_filename_component(_nccl_dir "${NCCL_LIBRARY}" DIRECTORY)
    if(BUILD_PY_IF AND _nccl_dir STREQUAL "${_wheel_nccl}/lib")
      if(DEEPMD_INSTALL_SDK OR PACKAGE_C)
        list(PREPEND _nccl_dir "$ORIGIN/../../nvidia/nccl/lib")
      else()
        set(_nccl_dir "$ORIGIN/../../nvidia/nccl/lib")
      endif()
    endif()
    set_property(
      TARGET deepmd_op_pt
      APPEND
      PROPERTY INSTALL_RPATH "${_nccl_dir}")
  endif()
endif()
