# Only the host numerics and the inline SDK helpers need optional CUDA calls.
# Device code links the runtime selected by the CUDA compiler.
add_library(deepmd_dyn_cudart SHARED cudart_stub.cc)
deepmd_target_defaults(deepmd_dyn_cudart)
target_compile_definitions(
  deepmd_dyn_cudart
  PRIVATE DP_CUDART="libcudart.so.${CUDAToolkit_VERSION_MAJOR}")
target_link_libraries(deepmd_dyn_cudart PRIVATE CUDA::toolkit ${CMAKE_DL_LIBS})
set_property(TARGET deepmd_dyn_cudart PROPERTY BUILD_RPATH
                                               "${CUDAToolkit_LIBRARY_DIR}")
if(NOT SKBUILD)
  set_property(TARGET deepmd_dyn_cudart PROPERTY INSTALL_RPATH
                                                 "${CUDAToolkit_LIBRARY_DIR}")
endif()
deepmd_install_runtime(deepmd_dyn_cudart EXPORT)
