add_executable(test_training_program test_program.cc)
deepmd_training_sources(test_training_program)
target_compile_features(test_training_program
                        PRIVATE cuda_std_${torch_standard})
target_include_directories(test_training_program SYSTEM
                           PRIVATE "${cccl_include}")
target_compile_options(
  test_training_program
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda>"
)
target_link_libraries(test_training_program PRIVATE native_test CUDA::cublas
                                                    CUDA::cublasLt)
set_target_properties(test_training_program PROPERTIES CUDA_RUNTIME_LIBRARY
                                                       Shared)
add_test(NAME training.program COMMAND test_training_program)
set_tests_properties(training.program PROPERTIES SKIP_RETURN_CODE 77)
