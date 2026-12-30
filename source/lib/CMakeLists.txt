# The host library and its device kernels share a C++ ABI. Only the host library
# owns the thread-local bindings used by plugins and operators.
function(deepmd_configure_numerics target)
  target_include_directories(
    ${target}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include>
           $<INSTALL_INTERFACE:include>)
  target_compile_definitions(
    ${target}
    PUBLIC
      "$<$<COMPILE_LANGUAGE:CXX,CUDA,HIP>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}>"
  )
  if(MSVC)
    # Both ewald.cc and the public switcher.h use the constants from <cmath>.
    target_compile_definitions(${target} PUBLIC _USE_MATH_DEFINES)
  endif()
  if(USE_CUDA_TOOLKIT)
    target_compile_definitions(${target}
                               PUBLIC $<BUILD_INTERFACE:DEEPMD_USE_CUDA>)
    target_link_libraries(${target} PUBLIC deepmd_dyn_cudart
                                           $<BUILD_INTERFACE:CUDA::toolkit>)
  elseif(USE_ROCM_TOOLKIT)
    target_compile_definitions(${target}
                               PUBLIC $<BUILD_INTERFACE:DEEPMD_USE_ROCM>)
  endif()

  if(APPLE)
    set_target_properties(${target} PROPERTIES INSTALL_RPATH "@loader_path")
  else()
    set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN")
  endif()
  deepmd_target_defaults(${target} ${ARGN})
  deepmd_install_runtime(${target} EXPORT)
endfunction()

if(USE_CUDA_TOOLKIT OR USE_ROCM_TOOLKIT)
  set(LIB_DEEPMD_GPU "deepmd_op_${DP_VARIANT}")
  add_subdirectory(src/gpu)
endif()

add_library(
  ${LIB_DEEPMD} SHARED
  src/SimulationRegion.cpp
  src/coord.cc
  src/env_mat.cc
  src/ewald.cc
  src/fmt_nlist.cc
  src/gelu.cc
  src/local_node_extent.cc
  src/map_aparam.cc
  src/neighbor_list.cc
  src/pair_tab.cc
  src/pairwise.cc
  src/prod_env_mat.cc
  src/prod_force.cc
  src/prod_force_grad.cc
  src/prod_virial.cc
  src/prod_virial_grad.cc
  src/region.cc
  src/soft_min_switch.cc
  src/soft_min_switch_force.cc
  src/soft_min_switch_force_grad.cc
  src/soft_min_switch_virial.cc
  src/soft_min_switch_virial_grad.cc
  src/tabulate.cc
  src/utilities.cc)
deepmd_configure_numerics(${LIB_DEEPMD} OPENMP)
if(USE_ROCM_TOOLKIT)
  target_link_libraries(${LIB_DEEPMD} PUBLIC $<BUILD_INTERFACE:hip::host>)
endif()
if(USE_CUDA_TOOLKIT OR USE_ROCM_TOOLKIT)
  target_link_libraries(${LIB_DEEPMD} INTERFACE ${LIB_DEEPMD_GPU})
endif()

if(DEEPMD_INSTALL_SDK)
  install(
    FILES include/SimulationRegion.h
          include/SimulationRegion_Impl.h
          include/canonical_binding.h
          include/canonical_profile.h
          include/coord.h
          include/device.h
          include/env_mat.h
          include/errors.h
          include/ewald.h
          include/fmt_nlist.h
          include/gelu.h
          include/gpu_cuda.h
          include/gpu_rocm.h
          include/local_node_extent.h
          include/map_aparam.h
          include/neighbor_list.h
          include/pair_tab.h
          include/pairwise.h
          include/prod_env_mat.h
          include/prod_force.h
          include/prod_force_grad.h
          include/prod_virial.h
          include/prod_virial_grad.h
          include/region.h
          include/soft_min_switch.h
          include/soft_min_switch_force.h
          include/soft_min_switch_force_grad.h
          include/soft_min_switch_virial.h
          include/soft_min_switch_virial_grad.h
          include/switcher.h
          include/tabulate.h
          include/utilities.h
    DESTINATION include/deepmd
    ${DEEPMD_SDK_COMPONENT})
endif()

if(BUILD_CPP_IF AND BUILD_TESTING)
  add_subdirectory(tests)
endif()
