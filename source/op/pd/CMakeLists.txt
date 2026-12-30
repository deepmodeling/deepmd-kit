add_library(deepmd_op_pd SHARED comm.cc)
deepmd_target_defaults(deepmd_op_pd MPI)
target_link_libraries(
  deepmd_op_pd
  PRIVATE ${LIB_DEEPMD}
          "${PADDLE_LIB_THIRD_PARTY_PATH}/glog/lib/libglog.a"
          "${PADDLE_LIB_THIRD_PARTY_PATH}/gflags/lib/libgflags.a"
          "${PADDLE_LIB_THIRD_PARTY_PATH}/xxhash/lib/libxxhash.a"
          "${PADDLE_LIB_THIRD_PARTY_PATH}/protobuf/lib/libprotobuf.a"
          Paddle::inference
          "${PADDLE_LIB_THIRD_PARTY_PATH}/mklml/lib/libmklml_intel.so"
          "${PADDLE_LIB_THIRD_PARTY_PATH}/mklml/lib/libiomp5.so"
          ${CMAKE_DL_LIBS}
          Threads::Threads)

if(APPLE)
  set(_origin "@loader_path")
else()
  set(_origin "$ORIGIN")
endif()
set_target_properties(
  deepmd_op_pd PROPERTIES BUILD_RPATH "${PADDLE_LIBRARY_PATH}"
                          INSTALL_RPATH "${_origin};${PADDLE_LIBRARY_PATH}")
deepmd_install_runtime(deepmd_op_pd EXPORT)
