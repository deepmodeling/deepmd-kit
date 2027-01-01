# SPDX-License-Identifier: LGPL-3.0-or-later
cmake_minimum_required(VERSION 3.25)
project(deepmd_lammps_mpi LANGUAGES CXX)
find_package(DeePMD CONFIG REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)
set(adapter
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../src/integrations/lammps/evaluation"
)
add_executable(test_submission test_submission.cpp "${adapter}/submission.cpp")
target_include_directories(test_submission PRIVATE "${adapter}")
target_compile_features(test_submission PRIVATE cxx_std_17)
target_link_libraries(test_submission PRIVATE DeePMD::c MPI::MPI_CXX)

set(DEEPMD_TEST_PROGRAMS
    ""
    CACHE PATH "Directory containing CPU domain.pt2")
if(DEEPMD_TEST_PROGRAMS)
  enable_testing()
  add_test(
    NAME lammps.submission
    COMMAND
      "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" 2 ${MPIEXEC_PREFLAGS}
      $<TARGET_FILE:test_submission> ${MPIEXEC_POSTFLAGS}
      "${DEEPMD_TEST_PROGRAMS}/domain.pt2")
  set_tests_properties(lammps.submission PROPERTIES TIMEOUT 60)
endif()
