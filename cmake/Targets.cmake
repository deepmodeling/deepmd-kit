set(LIB_DEEPMD deepmd)
set(LIB_DEEPMD_CC deepmd_cc)
set(LIB_DEEPMD_C deepmd_c)
set(LIB_DEEPMD_IPI deepmd_ipi)
set(DEEPMD_C_COMPILE_FEATURES c_std_99 cxx_std_11)
set(DEEPMD_C_HEADERS c_api.h deepmd.hpp atomic_outputs.h tensor.h
                     canonical_graph.h ensemble_statistics.h)

if(SKBUILD)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-ffile-prefix-map=a=b" DEEPMD_HAS_FILE_PREFIX_MAP)
endif()

function(deepmd_public_headers target)
  target_include_directories(
    ${target}
    PUBLIC "$<BUILD_INTERFACE:${DEEPMD_CPP_SOURCE_DIR}/include>"
           "$<BUILD_INTERFACE:${DEEPMD_PUBLIC_HEADERS_DIR}>"
           $<INSTALL_INTERFACE:include>)
endfunction()

function(deepmd_target_defaults target)
  cmake_parse_arguments(PARSE_ARGV 1 flags "OPENMP;MPI" "" "")
  # Assertions in the operators and their headers embed __FILE__ in wheels. NVCC
  # runs the host preprocessor for both host and device compilation.
  if(SKBUILD AND DEEPMD_HAS_FILE_PREFIX_MAP)
    foreach(
      root IN
      ITEMS "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}"
            ${TORCH_INCLUDE_DIRS} ${MPI_CXX_INCLUDE_DIRS}
            ${CUDAToolkit_INCLUDE_DIRS} ${LAMMPS_SOURCE_ROOT})
      set(map "-ffile-prefix-map=${root}=.")
      target_compile_options(
        ${target}
        PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX,HIP>:${map}>"
                "$<$<COMPILE_LANG_AND_ID:CUDA,Clang>:${map}>"
                "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=${map}>")
    endforeach()
  endif()
  if(ENABLE_NATIVE_OPTIMIZATION AND NOT MSVC)
    target_compile_options(
      ${target}
      PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:-march=native;-mtune=native>")
  endif()
  if(MSVC)
    set_property(TARGET ${target} PROPERTY WINDOWS_EXPORT_ALL_SYMBOLS ON)
  endif()
  if(flags_OPENMP AND TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(flags_MPI AND MPI_CXX_FOUND)
    target_link_libraries(${target} PRIVATE MPI::MPI_CXX)
    target_compile_definitions(${target} PRIVATE USE_MPI)
    if(DEEPMD_MPI_HAS_CUDA_QUERY)
      target_compile_definitions(${target} PRIVATE DEEPMD_MPI_HAS_CUDA_QUERY)
    endif()
  endif()
  if(DEEPMD_ENABLE_COVERAGE)
    target_link_libraries(${target} PRIVATE coverage_config)
  endif()
endfunction()
