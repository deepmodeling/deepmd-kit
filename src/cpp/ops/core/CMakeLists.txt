# The host library and its device kernels share a C++ ABI. Only the host library
# owns the thread-local bindings used by plugins and operators.
function(deepmd_configure_numerics target)
  deepmd_public_headers(${target})
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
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
    target_link_libraries(${target} PUBLIC $<BUILD_INTERFACE:CUDA::toolkit>)
  elseif(USE_ROCM_TOOLKIT)
    target_compile_definitions(${target}
                               PUBLIC $<BUILD_INTERFACE:DEEPMD_USE_ROCM>)
  endif()

  deepmd_target_defaults(${target} ${ARGN})
endfunction()

add_library(
  ${LIB_DEEPMD} SHARED
  "${DEEPMD_CPP_SOURCE_DIR}/runtime/execution/local_node_extent.cc"
  activation/cpu/gelu.cc
  environment/cpu/env_mat.cc
  environment/cpu/fmt_nlist.cc
  environment/cpu/map_aparam.cc
  environment/cpu/prod_env_mat.cc
  environment/cpu/prod_force.cc
  environment/cpu/prod_force_grad.cc
  environment/cpu/prod_virial.cc
  environment/cpu/prod_virial_grad.cc
  geometry/cpu/SimulationRegion.cpp
  geometry/cpu/coord.cc
  geometry/cpu/neighbor_list.cc
  geometry/cpu/pairwise.cc
  geometry/cpu/region.cc
  geometry/cpu/utilities.cc
  interactions/cpu/ewald.cc
  interactions/cpu/pair_tab.cc
  interactions/cpu/soft_min_switch.cc
  interactions/cpu/soft_min_switch_force.cc
  interactions/cpu/soft_min_switch_force_grad.cc
  interactions/cpu/soft_min_switch_virial.cc
  interactions/cpu/soft_min_switch_virial_grad.cc
  tabulation/cpu/tabulate.cc)
deepmd_configure_numerics(${LIB_DEEPMD} OPENMP)
deepmd_install_runtime(${LIB_DEEPMD} EXPORT)
if(USE_CUDA_TOOLKIT)
  if(WIN32)
    target_link_libraries(${LIB_DEEPMD} PUBLIC $<BUILD_INTERFACE:CUDA::cudart>)
  else()
    target_link_libraries(${LIB_DEEPMD} PUBLIC deepmd_dyn_cudart)
  endif()
endif()

if(USE_CUDA_TOOLKIT OR USE_ROCM_TOOLKIT)
  # The host library owns the neighbor-list transfers for both runtimes.
  target_sources(${LIB_DEEPMD} PRIVATE geometry/gpu/shared/neighbor_transfer.cc)
  set(gpu_sources
      activation/gpu/shared/gelu.cu
      environment/gpu/shared/prod_env_mat.cu
      environment/gpu/shared/prod_force.cu
      environment/gpu/shared/prod_force_grad.cu
      environment/gpu/shared/prod_virial.cu
      environment/gpu/shared/prod_virial_grad.cu
      geometry/gpu/shared/coord.cu
      geometry/gpu/shared/neighbor_list.cu
      geometry/gpu/shared/region.cu
      tabulation/gpu/shared/tabulate.cu)
  if(USE_ROCM_TOOLKIT)
    target_link_libraries(${LIB_DEEPMD} PUBLIC $<BUILD_INTERFACE:hip::host>)
    set_source_files_properties(${gpu_sources} PROPERTIES LANGUAGE HIP)
  endif()

  set(LIB_DEEPMD_GPU "deepmd_op_${DP_VARIANT}")
  add_library(${LIB_DEEPMD_GPU} SHARED ${gpu_sources})
  set(runtime_components "")
  if(USE_CUDA_TOOLKIT)
    set(runtime_components CUDART)
    set_property(TARGET ${LIB_DEEPMD_GPU} PROPERTY CUDA_RUNTIME_LIBRARY Shared)
    # A CPU client of the SDK must not load the CUDA device library or its
    # runtime. Keep the device kernels available to callers that use them.
    target_link_libraries(
      ${LIB_DEEPMD}
      INTERFACE "$<$<PLATFORM_ID:Linux>:-Wl,--push-state,--as-needed>"
                ${LIB_DEEPMD_GPU} "$<$<PLATFORM_ID:Linux>:-Wl,--pop-state>")
  else()
    target_link_libraries(${LIB_DEEPMD_GPU} PRIVATE hip::hipcub)
    target_compile_options(${LIB_DEEPMD_GPU} PRIVATE -fno-gpu-rdc)
    target_link_libraries(${LIB_DEEPMD} INTERFACE ${LIB_DEEPMD_GPU})
  endif()
  deepmd_configure_numerics(${LIB_DEEPMD_GPU})
  deepmd_install_runtime(${LIB_DEEPMD_GPU} EXPORT ${runtime_components})
endif()
