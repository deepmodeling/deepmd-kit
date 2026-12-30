include_guard(GLOBAL)

if("$ENV{DP_USE_MPICH2}" STREQUAL "1")
  set(MPI_EXECUTABLE_SUFFIX ".mpich")
endif()
# FindMPI caches wrapper output independently of the compiler. Keep user inputs
# and scope inferred header, library and flag paths to this build.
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

# The CUDA extension describes NVIDIA buffers only. A ROCm Torch build uses the
# same tensor dispatch key but must stage MPI transfers on the host.
if(MPI_CXX_FOUND AND DEEPMD_PT_CUDA)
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
  set(DEEPMD_MPI_HAS_CUDA_QUERY "${MPI_HAS_CUDA_QUERY_${_mpi_id}}")
  cmake_pop_check_state()
endif()
