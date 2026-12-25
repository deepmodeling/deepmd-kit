file(GLOB OP_SRC print_summary.cc comm.cc tabulate_multi_device.cc)
option(
  DEEPMD_CUDA_PORTABLE_PTX
  "Embed a lowest-supported PTX fallback in the PyTorch CUDA operator library"
  ON)

# Host-side graph operators, border exchange, and unconditional schema
# registration units. Schemas live in host-only translation units so every
# operator namespace remains visible on CPU-only builds while CUDA
# implementations compile only when CUDA is enabled.
list(
  APPEND
  OP_SRC
  border_exchange.cc
  graph_ops_schema.cc
  cpu/allocator_policy.cc
  cpu/edge_force_virial_cpu.cc
  cpu/graph_fitting_cpu.cc
  cpu/neighbor_search_cpu.cc
  cpu/nv_matrix_cpu.cc
  long_range/ops.cc)

include(dpa4c/sources.cmake)
deepmd_add_dpa4c_cpu_sources(OP_SRC)

# CUDA operator modules (require CUDA >= 11.8 and a CUDA-enabled PyTorch). The
# CUDA language is scoped per directory, so it is enabled here rather than
# inherited from the sibling GPU library.
if(USE_CUDA_TOOLKIT AND DEEPMD_TORCH_HAS_CUDA)
  find_package(CUDAToolkit REQUIRED)
  # The fused fitting network launches thread-block clusters through
  # cudaLaunchKernelEx and the cluster occupancy queries, which CUDA 11.8
  # introduced.
  if(CUDAToolkit_VERSION VERSION_LESS "11.8")
    message(
      FATAL_ERROR
        "The CUDA operators of the PyTorch backend require CUDA 11.8 or later, "
        "found CUDA ${CUDAToolkit_VERSION}")
  endif()
  option(DEEPMD_ENABLE_DPA1_HIGH_LMAX
         "Instantiate experimental DPA1 CUDA kernels for lmax greater than one"
         OFF)
  option(
    DEEPMD_ENABLE_DPA4_FP64
    "Instantiate float64 DPA4 CUDA training kernels for numerical validation"
    OFF)
  option(DEEPMD_ENABLE_DPA4_ALL_SHAPES
         "Instantiate extended DPA4C CUDA shapes beyond official presets" OFF)
  enable_language(CUDA)

  # Model-specific CUDA operator families (each owns its parallel shard rules
  # and per-source compile flags).
  include(cuda_shards.cmake)
  include(dpa4/sources.cmake)
  deepmd_add_dpa4_cuda_sources(OP_SRC)
  list(
    APPEND
    OP_SRC
    train/batch.cu
    train/engine.cc
    train/fitting.cu
    train/graph.cu
    train/linear.cu
    train/pair_index.cu
    train/primitives.cu
    train/program.cc
    train/scalar_pairs.cu)
  deepmd_add_dpa4c_cuda_sources(OP_SRC)

  # General graph, DPA1, fitting, and long-range CUDA operators.
  set(DPA1_GRAPH_COMPRESS_KERNEL_SRC)
  foreach(_c IN ITEMS 8 16 32 64 128 256)
    list(APPEND DPA1_GRAPH_COMPRESS_KERNEL_SRC "dpa1_graph_compress_c${_c}.cu")
  endforeach()
  unset(_c)

  list(
    APPEND
    OP_SRC
    border_exchange.cu
    contact_clamp.cu
    ragged_nv_graph.cu
    dpa1_graph_descriptor.cu
    dpa1_graph_compress.cu
    ${DPA1_GRAPH_COMPRESS_KERNEL_SRC}
    dpa1_graph_energy_force.cu
    graph_fitting.cu
    graph_session.cc
    edge_force_virial.cu
    long_range/direct_sum.cu
    long_range/domain_exchange.cc
    long_range/latent_charge_sum.cu
    long_range/mesh_sum.cu)

  set_property(
    SOURCE ragged_nv_graph.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--expt-relaxed-constexpr")
  # Run per-architecture nvcc device passes concurrently on the longest unit.
  set_property(
    SOURCE dpa1_graph_descriptor.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--threads=2")
  # Compressed DPA1 kernels and the long-range direct-sum pair loop use
  # --use_fast_math for single-instruction special functions.
  set_property(
    SOURCE ${DPA1_GRAPH_COMPRESS_KERNEL_SRC} long_range/direct_sum.cu
    APPEND
    PROPERTY COMPILE_OPTIONS "--use_fast_math")
  unset(DPA1_GRAPH_COMPRESS_KERNEL_SRC)
endif()

add_library(deepmd_op_pt MODULE ${OP_SRC})
# link: libdeepmd libtorch
target_link_libraries(deepmd_op_pt PRIVATE ${TORCH_LIBRARIES})
if(USE_CUDA_TOOLKIT AND DEEPMD_TORCH_HAS_CUDA)
  if(DEEPMD_CUDA_PORTABLE_PTX AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES
                                  "^(all|all-major)$")
    if(CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "OFF")
      set(DEEPMD_PT_CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES})
    else()
      set(DEEPMD_PT_CUDA_ARCHITECTURES)
    endif()
    if(CUDAToolkit_VERSION VERSION_LESS "13.0")
      list(APPEND DEEPMD_PT_CUDA_ARCHITECTURES "70-virtual")
    else()
      list(APPEND DEEPMD_PT_CUDA_ARCHITECTURES "75-virtual")
    endif()
    list(REMOVE_DUPLICATES DEEPMD_PT_CUDA_ARCHITECTURES)
    set_property(TARGET deepmd_op_pt PROPERTY CUDA_ARCHITECTURES
                                              ${DEEPMD_PT_CUDA_ARCHITECTURES})
  endif()
  target_link_libraries(deepmd_op_pt PRIVATE CUDA::cublas CUDA::cublasLt
                                             CUDA::cufft)
  # Operators that serve host and device rows order the device ones through the
  # c10 CUDA stream API of a CUDA-enabled PyTorch.
  target_compile_definitions(deepmd_op_pt PRIVATE DEEPMD_TORCH_HAS_CUDA)
  # libtorch headers require at least C++17, and PyTorch 2.14+ requires C++20.
  # Preserve an explicitly higher CUDA standard requested by the user.
  set(DEEPMD_PT_CUDA_STANDARD 17)
  if(NOT Torch_VERSION VERSION_LESS "2.14.0")
    set_if_higher(DEEPMD_PT_CUDA_STANDARD 20)
  endif()
  if(CMAKE_CUDA_STANDARD)
    set_if_higher(DEEPMD_PT_CUDA_STANDARD ${CMAKE_CUDA_STANDARD})
  endif()
  set_target_properties(
    deepmd_op_pt PROPERTIES CUDA_STANDARD ${DEEPMD_PT_CUDA_STANDARD}
                            CUDA_STANDARD_REQUIRED ON)
  if(DEEPMD_ENABLE_DPA1_HIGH_LMAX)
    target_compile_definitions(deepmd_op_pt
                               PRIVATE DEEPMD_ENABLE_DPA1_HIGH_LMAX=1)
  endif()
  if(DEEPMD_ENABLE_DPA4_FP64)
    target_compile_definitions(deepmd_op_pt PRIVATE DEEPMD_ENABLE_DPA4_FP64=1)
  endif()
  if(DEEPMD_ENABLE_DPA4_ALL_SHAPES)
    target_compile_definitions(deepmd_op_pt
                               PRIVATE DEEPMD_ENABLE_DPA4_ALL_SHAPES=1)
  endif()
  # Sharded CUDA dispatchers reference explicit template instantiations defined
  # in generated shards; resolve every symbol at link time so missing shards
  # fail the build instead of breaking runtime dlopen.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(deepmd_op_pt PRIVATE "LINKER:--no-undefined")
    # A multi-architecture CUDA image can exceed the reach of PC-relative host
    # relocations. Not all ELF linkers support augmenting the layout.
    include(CheckLinkerFlag)
    set(_fatbin_script "${CMAKE_CURRENT_SOURCE_DIR}/cuda_fatbin.ld")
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
if(${OP_CXX_ABI_PT} EQUAL ${OP_CXX_ABI})
  target_link_libraries(deepmd_op_pt PRIVATE ${LIB_DEEPMD})
else()
  target_link_libraries(deepmd_op_pt PRIVATE ${LIB_DEEPMD}_compat_cxxabi)
endif()
remove_definitions(-D_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI})
target_compile_definitions(
  deepmd_op_pt
  PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_PT}>"
         "$<$<COMPILE_LANGUAGE:CUDA>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI_PT}>")
if(APPLE)
  set_target_properties(deepmd_op_pt PROPERTIES INSTALL_RPATH "@loader_path")
else()
  set_target_properties(deepmd_op_pt PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

find_package(MPI)
if(MPI_FOUND)
  include(CheckCXXSymbolExists)
  set(CMAKE_REQUIRED_INCLUDES ${MPI_CXX_INCLUDE_DIRS})
  set(CMAKE_REQUIRED_LIBRARIES ${MPI_CXX_LIBRARIES})
  check_cxx_symbol_exists(MPIX_Query_cuda_support "mpi.h" CUDA_AWARE)
  if(NOT CUDA_AWARE)
    check_cxx_symbol_exists(MPIX_Query_cuda_support "mpi.h;mpi-ext.h" OMP_CUDA)
    if(NOT OMP_CUDA)
      target_compile_definitions(deepmd_op_pt PRIVATE NO_CUDA_AWARE)
    endif()
  endif()
  target_link_libraries(deepmd_op_pt PRIVATE MPI::MPI_CXX)
  target_compile_definitions(deepmd_op_pt PRIVATE USE_MPI)
  if(USE_CUDA_TOOLKIT AND DEEPMD_TORCH_HAS_CUDA)
    # CUDA wheels install NCCL beside torch. System and conda installations use
    # the ordinary CMake search paths. MPI remains available without it.
    find_path(NCCL_INCLUDE_DIR nccl.h
              HINTS "${PyTorch_LIBRARY_PATH}/../../nvidia/nccl/include")
    find_library(
      NCCL_LIBRARY
      NAMES nccl libnccl.so.2
      HINTS "${PyTorch_LIBRARY_PATH}/../../nvidia/nccl/lib")
    if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
      set_source_files_properties(
        border_exchange.cc PROPERTIES COMPILE_DEFINITIONS DEEPMD_HAS_NCCL
                                      INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
      target_link_libraries(deepmd_op_pt PRIVATE "${NCCL_LIBRARY}")
      get_filename_component(NCCL_LIBRARY_DIR "${NCCL_LIBRARY}" DIRECTORY)
      set_property(
        TARGET deepmd_op_pt
        APPEND
        PROPERTY INSTALL_RPATH "${NCCL_LIBRARY_DIR}")
    endif()
  endif()
endif()
if(CMAKE_TESTING_ENABLED)
  target_link_libraries(deepmd_op_pt PRIVATE coverage_config)
endif()

if(BUILD_PY_IF)
  install(TARGETS deepmd_op_pt DESTINATION deepmd/lib/)
else(BUILD_PY_IF)
  install(TARGETS deepmd_op_pt DESTINATION lib/)
endif(BUILD_PY_IF)
