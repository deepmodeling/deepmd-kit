if(DEFINED host_PKG_KOKKOS AND NOT host_PKG_KOKKOS)
  message(FATAL_ERROR "The selected LAMMPS host does not enable PKG_KOKKOS")
endif()
target_include_directories(deepmd_lmp_objects PRIVATE "${lmp_src}/KOKKOS")
target_compile_definitions(deepmd_lmp_objects PRIVATE LMP_KOKKOS)
if(Kokkos_ENABLE_CUDA
   OR Kokkos_ENABLE_HIP
   OR Kokkos_ENABLE_SYCL
   OR Kokkos_ENABLE_OPENMPTARGET)
  target_compile_definitions(deepmd_lmp_objects PRIVATE LMP_KOKKOS_GPU)
endif()
if(host_KOKKOS_PREC)
  string(TOLOWER "${host_KOKKOS_PREC}" precision)
  set(lmp_double DOUBLE_DOUBLE)
  set(lmp_mixed SINGLE_DOUBLE)
  set(lmp_single SINGLE_SINGLE)
  target_compile_definitions(deepmd_lmp_objects
                             PRIVATE "LMP_KOKKOS_${lmp_${precision}}")
endif()
if(host_KOKKOS_LAYOUT)
  string(TOUPPER "${host_KOKKOS_LAYOUT}" layout)
  target_compile_definitions(deepmd_lmp_objects
                             PRIVATE LMP_KOKKOS_LAYOUT_${layout})
endif()

deepmd_plugin_compile_requirements(Kokkos::kokkos)
target_link_options(deepmd_lmp_objects INTERFACE
                    "$<TARGET_PROPERTY:Kokkos::kokkos,INTERFACE_LINK_OPTIONS>")
foreach(dependency IN ITEMS Kokkos::CUDA Kokkos::LIBDL)
  if(TARGET ${dependency})
    target_link_libraries(deepmd_lmp_objects PRIVATE ${dependency})
  endif()
endforeach()
if(Kokkos_ENABLE_CUDA
   AND TARGET deepmd_backend_ptexpt
   AND NOT DP_USING_C_API)
  # The plugin borrows the host runtime. A standalone device test links it.
  add_executable(test_compact_direct EXCLUDE_FROM_ALL
                 ../tests/test_compact_direct.cpp)
  deepmd_target_defaults(test_compact_direct)
  target_include_directories(
    test_compact_direct
    PRIVATE "$<TARGET_PROPERTY:deepmd_lmp_objects,INCLUDE_DIRECTORIES>")
  target_compile_definitions(
    test_compact_direct
    PRIVATE "$<TARGET_PROPERTY:deepmd_lmp_objects,COMPILE_DEFINITIONS>")
  target_link_libraries(test_compact_direct
                        PRIVATE Kokkos::kokkos ${LIB_DEEPMD_CC} ${LIB_DEEPMD})
  set(kokkos_test test_compact_direct)
endif()
if(Kokkos_ENABLE_CUDA AND NOT Kokkos_COMPILE_LANGUAGE STREQUAL "CUDA")
  kokkos_compiler_is_nvcc(is_nvcc "${CMAKE_CXX_COMPILER}")
  if(NOT is_nvcc AND (NOT DEFINED Kokkos_LAUNCH_COMPILER
                      OR Kokkos_LAUNCH_COMPILER))
    foreach(tool IN ITEMS Kokkos_COMPILE_LAUNCHER Kokkos_NVCC_WRAPPER)
      if(NOT ${tool} AND host_${tool})
        set(${tool} "${host_${tool}}")
      endif()
    endforeach()
    kokkos_compilation(TARGET deepmd_lmp_objects ${plugins} ${kokkos_test})
  endif()
endif()

if(TARGET ${LIB_DEEPMD})
  deepmd_lammps_binding(deepmd_lmp_objects ${LIB_DEEPMD})
  if(NOT DEEPMD_C_ROOT)
    target_include_directories(
      deepmd_lmp_objects PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../lib/include")
  endif()
endif()

deepmd_kokkos_host(deepmd_lmp_objects "${lmp_src}")
if(DEEPMD_LAMMPS_RESIDENT)
  add_executable(test_resident_leaders EXCLUDE_FROM_ALL
                 ../tests/test_resident_leaders.cpp)
  target_compile_features(test_resident_leaders PRIVATE cxx_std_20)
  target_link_libraries(test_resident_leaders PRIVATE MPI::MPI_CXX)
endif()
