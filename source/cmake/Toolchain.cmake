# Compiler and device requirements shared across native targets.
macro(set_if_higher variable minimum)
  if(NOT DEFINED ${variable} OR ${variable} LESS ${minimum})
    set(${variable} ${minimum})
  endif()
endmacro()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set_if_higher(CMAKE_CXX_STANDARD 11)
set(DP_VARIANT cpu)
if(NOT DEEPMD_C_ROOT)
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

if(USE_CUDA_TOOLKIT OR ENABLE_PYTORCH)
  if(NOT CUDAToolkit_ROOT AND CUDA_TOOLKIT_ROOT_DIR)
    set(CUDAToolkit_ROOT "${CUDA_TOOLKIT_ROOT_DIR}")
  endif()
  set(_cuda_root "${CUDAToolkit_ROOT}")
  if(NOT _cuda_root)
    set(_cuda_root "$ENV{CUDAToolkit_ROOT}")
  endif()
  _deepmd_check_cuda_path(toolkit "${DEEPMD_CUDA_ROOT}" "${_cuda_root}")
  if(USE_CUDA_TOOLKIT)
    find_package(CUDAToolkit 9 REQUIRED)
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
  set_if_higher(CMAKE_CUDA_STANDARD 11)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION
                                              VERSION_GREATER_EQUAL 14)
    set_if_higher(CMAKE_CUDA_STANDARD 14)
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    set_if_higher(CMAKE_CXX_STANDARD 17)
    set_if_higher(CMAKE_CUDA_STANDARD 17)
  endif()
  set(DP_VARIANT cuda)
elseif(USE_ROCM_TOOLKIT)
  enable_language(HIP)
  set_if_higher(CMAKE_HIP_STANDARD 14)
  list(APPEND CMAKE_PREFIX_PATH "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  find_package(hip REQUIRED)
  find_package(hipcub REQUIRED)
  set(DP_VARIANT rocm)
endif()

find_package(Threads REQUIRED)
if(NOT DEEPMD_C_ROOT)
  find_package(OpenMP QUIET COMPONENTS CXX)
endif()
if(ENABLE_PYTORCH
   OR ENABLE_PADDLE
   OR (BUILD_CPP_IF AND (LAMMPS_VERSION OR LAMMPS_SOURCE_ROOT)))
  if("$ENV{DP_USE_MPICH2}" STREQUAL "1")
    set(MPI_EXECUTABLE_SUFFIX ".mpich")
  endif()
  # FindMPI caches wrapper output independently of the compiler. Keep user
  # inputs and scope inferred header, library and flag paths to this build.
  get_cmake_property(_cache_before_mpi CACHE_VARIABLES)
  find_package(MPI COMPONENTS CXX)
  get_cmake_property(_mpi_entries CACHE_VARIABLES)
  list(FILTER _mpi_entries INCLUDE REGEX
       "^MPI(_CXX_|_[a-zA-Z0-9_]+_LIBRARY$|_RESULT_CXX_|EXEC_EXECUTABLE$)")
  foreach(_entry IN LISTS _mpi_entries)
    if(NOT _entry IN_LIST _cache_before_mpi)
      set(${_entry} "${${_entry}}")
      unset(${_entry} CACHE)
    endif()
  endforeach()
endif()

if(MPI_CXX_FOUND AND (ENABLE_PYTORCH OR ENABLE_PADDLE))
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)
  string(
    SHA256 _mpi_id
           "${MPI_CXX_COMPILER};${MPI_CXX_INCLUDE_DIRS};${MPI_CXX_LIBRARIES}")
  check_cxx_source_compiles(
    [=[
    #include <mpi.h>
    #if __has_include(<mpi-ext.h>)
    #include <mpi-ext.h>
    #endif
    int main() {return MPIX_Query_cuda_support();}
  ]=]
    MPI_HAS_CUDA_QUERY_${_mpi_id})
  set(DEEPMD_MPI_CUDA_AWARE "${MPI_HAS_CUDA_QUERY_${_mpi_id}}")
  cmake_pop_check_state()
endif()

function(deepmd_target_defaults target)
  cmake_parse_arguments(PARSE_ARGV 1 flags "OPENMP;MPI" "" "")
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
    if(NOT DEEPMD_MPI_CUDA_AWARE)
      target_compile_definitions(${target} PRIVATE NO_CUDA_AWARE)
    endif()
  endif()
  if(BUILD_TESTING)
    target_link_libraries(${target} PRIVATE coverage_config)
  endif()
endfunction()
