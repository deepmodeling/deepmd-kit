# Record only the libraries delivered to Python.
if(TARGET deepmd_op_pt)
  set(ENABLE_PYTORCH 1)
else()
  set(ENABLE_PYTORCH 0)
  set(Torch_VERSION "")
  set(OP_CXX_ABI "")
endif()
if(SKBUILD OR NOT TARGET deepmd_op_pt)
  set(TORCH_INCLUDE_DIRS "")
  set(PyTorch_LIBRARY_PATH "")
else()
  deepmd_delivery_paths(TORCH_INCLUDE_DIRS ${TORCH_INCLUDE_DIRS})
  deepmd_delivery_paths(PyTorch_LIBRARY_PATH ${PyTorch_LIBRARY_PATH})
endif()
if(TARGET deepmd_op_cuda)
  set(DEEPMD_CUDA_VERSION "${CUDAToolkit_VERSION}")
endif()
if(NOT TARGET deepmd_lmpplugin)
  set(LAMMPS_VERSION "")
endif()
if(NOT SKBUILD)
  set(DEEPMD_PYTHON_PREFIX "@CMAKE_INSTALL_PREFIX@")
endif()
deepmd_install_config(
  run_config.ini "${CMAKE_CURRENT_BINARY_DIR}/run_config.ini" deepmd/lib
  COMPONENT python)
install(
  FILES __init__.py
  DESTINATION deepmd/lib
  COMPONENT python)
