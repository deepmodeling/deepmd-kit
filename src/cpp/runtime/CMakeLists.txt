find_path(
  DEEPMD_AOTI_INCLUDE_DIR
  NAMES torch/csrc/inductor/aoti_package/model_package_loader.h
  PATHS ${TORCH_INCLUDE_DIRS}
  NO_DEFAULT_PATH NO_CACHE REQUIRED)

add_library(
  deepmd_runtime SHARED
  runtime_entry.cc model/NativeSpinModel.cc model/PotentialModel.cc
  model/TensorModel.cc model/VirtualSpinModel.cc session/energy.cc)
# ATen parallelizes host graph assembly through OpenMP.
deepmd_target_defaults(deepmd_runtime OPENMP MPI)
target_include_directories(
  deepmd_runtime PRIVATE . "${DEEPMD_CPP_SOURCE_DIR}/api/cc"
                         "${DEEPMD_CPP_SOURCE_DIR}/ops/torch/workspace")
target_link_libraries(deepmd_runtime PRIVATE ${LIB_DEEPMD_CC} deepmd_json
                                             ${TORCH_LIBRARIES})
set_target_properties(deepmd_runtime PROPERTIES BUILD_RPATH
                                                "${PyTorch_LIBRARY_PATH}")
deepmd_install_runtime(deepmd_runtime)
