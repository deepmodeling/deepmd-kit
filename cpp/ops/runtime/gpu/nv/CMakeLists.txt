enable_language(ASM)
find_package(
  Python3
  COMPONENTS Interpreter
  REQUIRED)

set(implib_dir "${PROJECT_SOURCE_DIR}/cpp/third_party/implib")
# Use one host architecture for both the generated sources and their inputs.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" implib_arch)
string(REGEX MATCH "^[^-]+" implib_arch "${implib_arch}")
if(implib_arch STREQUAL "arm64")
  set(implib_arch aarch64)
elseif(implib_arch MATCHES "^arm")
  set(implib_arch arm)
elseif(implib_arch STREQUAL "amd64")
  set(implib_arch x86_64)
endif()
set(arch_dir "${implib_dir}/arch/${implib_arch}")

get_target_property(cudart CUDA::cudart IMPORTED_LOCATION)
cmake_path(GET cudart FILENAME cudart_name)
set(stub_sources "${cudart_name}.tramp.S" "${cudart_name}.init.c")
add_custom_command(
  OUTPUT ${stub_sources}
  COMMAND
    Python3::Interpreter "${implib_dir}/implib-gen.py" "${cudart}" --target
    "${implib_arch}" --dlopen-callback DP_cudart_dlopen --dlsym-callback
    DP_cudart_dlsym
  DEPENDS "${cudart}" "${implib_dir}/implib-gen.py"
          "${implib_dir}/arch/common/init.c.tpl" "${arch_dir}/config.ini"
          "${arch_dir}/table.S.tpl" "${arch_dir}/trampoline.S.tpl"
  VERBATIM)

add_library(deepmd_dyn_cudart SHARED cudart_stub.cc ${stub_sources})
deepmd_target_defaults(deepmd_dyn_cudart)
target_compile_definitions(
  deepmd_dyn_cudart
  PRIVATE IMPLIB_EXPORT_SHIMS
          "$<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}>")
target_link_libraries(deepmd_dyn_cudart PRIVATE CUDA::toolkit ${CMAKE_DL_LIBS})
set_property(TARGET deepmd_dyn_cudart PROPERTY BUILD_RPATH
                                               "${CUDAToolkit_LIBRARY_DIR}")
if(NOT SKBUILD)
  set_property(TARGET deepmd_dyn_cudart PROPERTY INSTALL_RPATH
                                                 "${CUDAToolkit_LIBRARY_DIR}")
endif()
deepmd_install_runtime(deepmd_dyn_cudart EXPORT)
