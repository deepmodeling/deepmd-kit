# TensorFlow C++ includes the C API used by JAX2TF SavedModels.
if(TARGET TensorFlow::tensorflow_cc)
  add_library(TensorFlow::tensorflow_c ALIAS TensorFlow::tensorflow_cc)
  set(TensorFlowC_FOUND TRUE)
  set(TensorFlowC_INCLUDE_DIRS "${TensorFlow_INCLUDE_DIRS}")
  set(TensorFlowC_LIBRARIES "${TensorFlow_LIBRARY}")
  set(TensorFlowC_LIBRARY_PATH "${TensorFlow_LIBRARY_PATH}")
  return()
endif()

# Preserve explicit overrides while following changes to TensorFlowC_ROOT and
# the active search prefixes on reconfiguration.
find_path(
  TENSORFLOWC_INCLUDE_DIR
  NAMES tensorflow/c/c_api.h
  PATH_SUFFIXES include NO_CACHE)
find_library(
  TENSORFLOWC_LIBRARY
  NAMES tensorflow
  PATH_SUFFIXES lib NO_CACHE)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(
  TensorFlowC REQUIRED_VARS TENSORFLOWC_LIBRARY TENSORFLOWC_INCLUDE_DIR)

if(TensorFlowC_FOUND)
  get_filename_component(TensorFlowC_INCLUDE_DIRS "${TENSORFLOWC_INCLUDE_DIR}"
                         ABSOLUTE)
  set(TensorFlowC_LIBRARIES "${TENSORFLOWC_LIBRARY}")
  get_filename_component(TensorFlowC_LIBRARY_PATH "${TENSORFLOWC_LIBRARY}"
                         DIRECTORY)
  add_library(TensorFlow::tensorflow_c SHARED IMPORTED GLOBAL)
  set_property(TARGET TensorFlow::tensorflow_c
               PROPERTY IMPORTED_LOCATION "${TENSORFLOWC_LIBRARY}")
  target_include_directories(TensorFlow::tensorflow_c
                             INTERFACE "${TensorFlowC_INCLUDE_DIRS}")
endif()
