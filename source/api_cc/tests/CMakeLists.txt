deepmd_add_api_test(runUnitTests_cc runUnitTest_cc)
set_tests_properties(runUnitTest_cc PROPERTIES ENVIRONMENT
                                               "TF_DISABLE_MLIR_BRIDGE=1")

if(TARGET deepmd_backend_ptexpt)
  target_include_directories(runUnitTests_cc PRIVATE ../../op/pt/runtime)
endif()

# Session lifecycle tests instantiate the TensorFlow and JAX classes directly.
if(TARGET deepmd_backend_tf)
  # TensorFlow's generated headers require its own protobuf, not Torch's copy.
  target_include_directories(runUnitTests_cc SYSTEM BEFORE
                             PRIVATE ${TensorFlow_INCLUDE_DIRS})
  target_link_libraries(
    runUnitTests_cc PRIVATE deepmd_backend_tf TensorFlow::tensorflow_cc
                            TensorFlow::tensorflow_framework)
endif()
if(TARGET deepmd_backend_jax)
  target_link_libraries(runUnitTests_cc PRIVATE deepmd_backend_jax
                                                TensorFlow::tensorflow_c)
endif()
