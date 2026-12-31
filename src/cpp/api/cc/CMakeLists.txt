# The SDK loads the model runtime on demand and has no Torch dependency.
add_library(
  ${LIB_DEEPMD_CC} SHARED
  AtomMap.cc
  common.cc
  DeepBaseModel.cc
  DeepPot.cc
  DeepSpin.cc
  DeepTensor.cc
  runtime_loader.cc)
deepmd_target_defaults(${LIB_DEEPMD_CC})
target_compile_features(${LIB_DEEPMD_CC} PUBLIC cxx_std_11)
target_include_directories(${LIB_DEEPMD_CC}
                           PRIVATE "${PROJECT_BINARY_DIR}/include/deepmd")

# An SDK-only build can also load a runtime from another prefix.
if(ENABLE_PYTORCH)
  set(runtime_library "$<TARGET_FILE_NAME:deepmd_runtime>")
  set(operator_library "$<TARGET_FILE_NAME:deepmd_op_pt>")
else()
  set(runtime_library
      "${CMAKE_SHARED_LIBRARY_PREFIX}deepmd_runtime${CMAKE_SHARED_LIBRARY_SUFFIX}"
  )
  set(operator_library
      "${CMAKE_SHARED_MODULE_PREFIX}deepmd_op_pt${CMAKE_SHARED_MODULE_SUFFIX}")
endif()
target_compile_definitions(
  ${LIB_DEEPMD_CC} PRIVATE DEEPMD_RUNTIME_LIBRARY="${runtime_library}"
                           DEEPMD_OPERATOR_LIBRARY="${operator_library}")

# A runtime from a separate prefix must resolve against this SDK's core.
target_link_libraries(
  ${LIB_DEEPMD_CC}
  PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,--no-as-needed>"
  PUBLIC ${LIB_DEEPMD}
  PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,--as-needed>" ${CMAKE_DL_LIBS}
          Threads::Threads)
if(ENABLE_PYTORCH)
  # Build-tree modules live in different directories. The installed libraries
  # resolve both modules next to the SDK.
  set_property(
    TARGET ${LIB_DEEPMD_CC}
    APPEND
    PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:deepmd_runtime>"
             "$<TARGET_FILE_DIR:deepmd_op_pt>")
endif()
deepmd_install_runtime(${LIB_DEEPMD_CC} EXPORT)
