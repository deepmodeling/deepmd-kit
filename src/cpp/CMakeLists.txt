if(USE_CUDA_TOOLKIT AND NOT WIN32)
  add_subdirectory(ops/runtime/gpu/nv)
endif()
add_subdirectory(ops/core)
if(ENABLE_PYTORCH)
  add_subdirectory(ops/torch)
endif()

if(BUILD_CPP_IF)
  configure_file(
    "${DEEPMD_PUBLIC_HEADERS_DIR}/version.h.in"
    "${PROJECT_BINARY_DIR}/include/deepmd/version.h" @ONLY ESCAPE_QUOTES)
  add_subdirectory(api/cc)
  add_subdirectory(api/c)
  if(ENABLE_PYTORCH)
    add_subdirectory(runtime)
  endif()
endif()
