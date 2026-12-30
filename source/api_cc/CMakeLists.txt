if(APPLE)
  set(_origin "@loader_path")
else()
  set(_origin "$ORIGIN")
endif()

# The C++ API dispatches through the plugin ABI and has no framework dependency.
add_library(
  ${LIB_DEEPMD_CC} SHARED
  src/AtomMap.cc
  src/BackendPlugin.cc
  src/common.cc
  src/DataModifier.cc
  src/DeepBaseModel.cc
  src/DeepPot.cc
  src/DeepSpin.cc
  src/DeepTensor.cc)
deepmd_target_defaults(${LIB_DEEPMD_CC})
# A backend loaded from a separate prefix must resolve against this SDK's core,
# even when all its consumers enter through the plugin interface.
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

# The loader in libdeepmd_cc resolves operators by name in the build tree.
# Installed plugins locate their operators in the same directory.
foreach(operator IN ITEMS ${LIB_DEEPMD_OP} deepmd_op_pt deepmd_op_pd)
  if(TARGET ${operator})
    set_property(
      TARGET ${LIB_DEEPMD_CC}
      APPEND
      PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:${operator}>")
  endif()
endforeach()
deepmd_install_runtime(${LIB_DEEPMD_CC} EXPORT)

function(deepmd_configure_backend_plugin target runtime_path)
  deepmd_target_defaults(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE ${LIB_DEEPMD_CC})
  target_include_directories(${target} PRIVATE src)
  set_target_properties(
    ${target} PROPERTIES BUILD_RPATH "${runtime_path}"
                         INSTALL_RPATH "${_origin};${runtime_path}")
endfunction()

if(ENABLE_TENSORFLOW)
  add_library(
    deepmd_backend_tf SHARED
    src/tf/commonTF.cc src/tf/DataModifierTF.cc src/tf/DeepPotTF.cc
    src/tf/DeepPotTFPlugin.cc src/tf/DeepSpinTF.cc src/tf/DeepTensorTF.cc)
  deepmd_configure_backend_plugin(deepmd_backend_tf
                                  "${TensorFlow_LIBRARY_PATH}")
  target_compile_definitions(deepmd_backend_tf PRIVATE BUILD_TENSORFLOW
                                                       TF_PRIVATE)
  if(UNIX AND NOT APPLE)
    target_link_libraries(
      deepmd_backend_tf
      PRIVATE -Wl,--no-as-needed TensorFlow::tensorflow_cc -Wl,--as-needed
              TensorFlow::tensorflow_framework)
  else()
    target_link_libraries(
      deepmd_backend_tf PRIVATE TensorFlow::tensorflow_cc
                                TensorFlow::tensorflow_framework)
  endif()
  deepmd_install_runtime(deepmd_backend_tf PLUGIN)
endif()

if(ENABLE_PYTORCH AND OP_CXX_ABI_PT EQUAL OP_CXX_ABI)
  add_library(
    deepmd_backend_pt SHARED src/pt/DeepPotPT.cc src/pt/DeepPotPTPlugin.cc
                             src/pt/DeepSpinPT.cc src/pt/DeepTensorPT.cc)
  add_library(
    deepmd_backend_ptexpt SHARED
    src/pt_expt/DeepPotPTExpt.cc src/pt_expt/DeepPotPTExptPlugin.cc
    src/pt_expt/DeepSpinPTExpt.cc src/pt_expt/NativeSpinPTExpt.cc)
  deepmd_configure_backend_plugin(deepmd_backend_pt "${PyTorch_LIBRARY_PATH}"
                                  MPI)
  # ATen parallelizes host graph assembly through its OpenMP backend.
  deepmd_configure_backend_plugin(deepmd_backend_ptexpt
                                  "${PyTorch_LIBRARY_PATH}" OPENMP MPI)
  foreach(backend IN ITEMS deepmd_backend_pt deepmd_backend_ptexpt)
    target_link_libraries(${backend} PRIVATE "${TORCH_LIBRARIES}")
    target_compile_definitions(${backend} PRIVATE BUILD_PYTORCH)
    deepmd_install_runtime(${backend} PLUGIN)
  endforeach()
  target_include_directories(deepmd_backend_ptexpt PRIVATE ../op/pt/runtime)
  if(DEEPMD_PT_CUDA)
    target_compile_definitions(deepmd_backend_ptexpt
                               PRIVATE DEEPMD_TORCH_HAS_CUDA)
  endif()
endif()

if(ENABLE_JAX)
  add_library(deepmd_backend_jax SHARED src/jax/DeepPotJAX.cc
                                        src/jax/DeepPotJAXPlugin.cc)
  deepmd_configure_backend_plugin(deepmd_backend_jax
                                  "${TensorFlowC_LIBRARY_PATH}")
  target_link_libraries(deepmd_backend_jax PRIVATE TensorFlow::tensorflow_c)
  target_compile_definitions(deepmd_backend_jax PRIVATE BUILD_JAX)
  deepmd_install_runtime(deepmd_backend_jax PLUGIN)
endif()

if(ENABLE_PADDLE
   AND (NOT BUILD_PY_IF
        OR DEEPMD_INSTALL_SDK
        OR PACKAGE_C))
  add_library(deepmd_backend_pd SHARED src/pd/DeepPotPD.cc
                                       src/pd/DeepPotPDPlugin.cc)
  deepmd_configure_backend_plugin(deepmd_backend_pd "${PADDLE_LIBRARY_PATH}")
  target_link_libraries(deepmd_backend_pd PRIVATE Paddle::inference)
  target_compile_definitions(deepmd_backend_pd PRIVATE BUILD_PADDLE)
  if(USE_ROCM_TOOLKIT)
    target_link_libraries(deepmd_backend_pd
                          PRIVATE "${hip_LIB_INSTALL_DIR}/libgalaxyhip.so")
  endif()
  deepmd_install_runtime(deepmd_backend_pd PLUGIN SDK_ONLY)
endif()

if(DEEPMD_INSTALL_SDK)
  # The C interface owns canonical_graph.h in both SDK and C-only packages.
  install(
    FILES include/AtomMap.h
          include/BackendPlugin.h
          include/common.h
          include/commonPT.h
          include/commonTF.h
          include/DataModifier.h
          include/DataModifierTF.h
          include/DeepBaseModel.h
          include/DeepPot.h
          include/DeepPotJAX.h
          include/DeepPotPD.h
          include/DeepPotPT.h
          include/DeepPotPTExpt.h
          include/DeepPotTF.h
          include/DeepSpin.h
          include/DeepSpinPT.h
          include/DeepSpinPTExpt.h
          include/DeepSpinTF.h
          include/DeepTensor.h
          include/DeepTensorPT.h
          include/DeepTensorTF.h
          include/graph_assembly.h
          include/NativeSpinPTExpt.h
          include/tf_private.h
          include/tf_public.h
    DESTINATION include/deepmd
    ${DEEPMD_SDK_COMPONENT})

  # Keep the low-precision library name as a relative compatibility link.
  set(library "${CMAKE_SHARED_LIBRARY_PREFIX}${LIB_DEEPMD_CC}")
  set(low_library
      "${CMAKE_CURRENT_BINARY_DIR}/${library}${LOW_PREC_VARIANT}${CMAKE_SHARED_LIBRARY_SUFFIX}"
  )
  file(CREATE_LINK "${library}${CMAKE_SHARED_LIBRARY_SUFFIX}" "${low_library}"
       SYMBOLIC)
  install(
    FILES "${low_library}"
    DESTINATION lib
    ${DEEPMD_SDK_COMPONENT})
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
