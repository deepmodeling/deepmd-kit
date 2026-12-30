if(APPLE)
  set(_origin "@loader_path")
else()
  set(_origin "$ORIGIN")
endif()

# The SDK loads the model runtime on demand and has no Torch dependency.
add_library(
  ${LIB_DEEPMD_CC} SHARED
  src/AtomMap.cc
  src/common.cc
  src/DeepBaseModel.cc
  src/DeepPot.cc
  src/DeepSpin.cc
  src/DeepTensor.cc
  src/Runtime.cc)
deepmd_target_defaults(${LIB_DEEPMD_CC})
# A runtime from a separate prefix must resolve against this SDK's core.
target_link_libraries(
  ${LIB_DEEPMD_CC}
  PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,--push-state,--no-as-needed>"
  PUBLIC ${LIB_DEEPMD}
  PRIVATE "$<$<PLATFORM_ID:Linux>:-Wl,--pop-state>" ${CMAKE_DL_LIBS})
target_compile_features(${LIB_DEEPMD_CC} PUBLIC cxx_std_11)
target_include_directories(
  ${LIB_DEEPMD_CC}
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../api_c/include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
         $<INSTALL_INTERFACE:include>)
target_precompile_headers(${LIB_DEEPMD_CC} PRIVATE [["common.h"]])
set_target_properties(${LIB_DEEPMD_CC} PROPERTIES INSTALL_RPATH "${_origin}")
deepmd_install_runtime(${LIB_DEEPMD_CC} EXPORT)

if(ENABLE_PYTORCH)
  find_path(
    DEEPMD_AOTI_INCLUDE_DIR
    NAMES torch/csrc/inductor/aoti_package/model_package_loader.h
    PATHS ${TORCH_INCLUDE_DIRS}
    NO_DEFAULT_PATH NO_CACHE REQUIRED)

  # The SDK resolves the operator by name in the build tree. Installed runtimes
  # locate their operators in the same directory.
  set_property(
    TARGET ${LIB_DEEPMD_CC}
    APPEND
    PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:deepmd_op_pt>")

  add_library(
    deepmd_backend_ptexpt SHARED
    src/pt_expt/DeepPotPTExpt.cc src/pt_expt/DeepSpinPTExpt.cc
    src/pt_expt/DeepTensorPTExpt.cc src/pt_expt/NativeSpinPTExpt.cc
    src/pt_expt/Runtime.cc)
  # ATen parallelizes host graph assembly through OpenMP.
  deepmd_target_defaults(deepmd_backend_ptexpt OPENMP MPI)
  target_link_libraries(deepmd_backend_ptexpt PRIVATE ${LIB_DEEPMD_CC}
                                                      "${TORCH_LIBRARIES}")
  target_include_directories(deepmd_backend_ptexpt PRIVATE src ../op/pt/runtime)
  set_target_properties(
    deepmd_backend_ptexpt
    PROPERTIES BUILD_RPATH "${PyTorch_LIBRARY_PATH}"
               INSTALL_RPATH "${_origin};${PyTorch_LIBRARY_PATH}")
  if(DEEPMD_PT_CUDA)
    target_compile_definitions(deepmd_backend_ptexpt
                               PRIVATE DEEPMD_TORCH_HAS_CUDA)
  endif()
  deepmd_install_runtime(deepmd_backend_ptexpt)
endif()

if(DEEPMD_INSTALL_SDK)
  # The shared tensor and canonical graph headers ship with the C interface.
  install(
    FILES include/AtomMap.h include/common.h include/DeepBaseModel.h
          include/DeepPot.h include/DeepSpin.h include/DeepTensor.h
    DESTINATION include/deepmd
    ${DEEPMD_SDK_COMPONENT})
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
