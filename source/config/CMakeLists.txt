# Record only the libraries delivered to Python.
if(ENABLE_PYTORCH)
  set(ENABLE_PYTORCH 1)
  deepmd_delivery_paths(TORCH_INCLUDE_DIRS ${TORCH_INCLUDE_DIRS})
  deepmd_delivery_paths(PyTorch_LIBRARY_PATH ${PyTorch_LIBRARY_PATH})
else()
  set(ENABLE_PYTORCH 0)
  set(TORCH_INCLUDE_DIRS "")
  set(PyTorch_LIBRARY_PATH "")
  set(Torch_VERSION "")
  set(OP_CXX_ABI "")
endif()
if(USE_CUDA_TOOLKIT)
  set(DEEPMD_CUDA_VERSION "${CUDAToolkit_VERSION}")
endif()
if(NOT SKBUILD)
  set(DEEPMD_PYTHON_PREFIX "${CMAKE_INSTALL_PREFIX}")
endif()
configure_file(run_config.ini run_config.ini @ONLY)
install(
  FILES "${CMAKE_CURRENT_BINARY_DIR}/run_config.ini" __init__.py
  DESTINATION deepmd/lib
  COMPONENT python)
