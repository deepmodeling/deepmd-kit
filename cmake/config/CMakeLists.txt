# Record only the libraries delivered to Python.
if(TARGET deepmd_op_pt)
  set(ENABLE_PYTORCH 1)
else()
  set(ENABLE_PYTORCH 0)
  set(Torch_VERSION "")
  set(OP_CXX_ABI "")
endif()
if(TARGET deepmd_op_cuda OR DEEPMD_PT_CUDA)
  set(DEEPMD_CUDA_VERSION "${CUDAToolkit_VERSION}")
endif()
if(TARGET deepmd_lmpplugin)
  get_target_property(LAMMPS_VERSION deepmd_lmpplugin DEEPMD_LMP_VERSION)
else()
  set(LAMMPS_VERSION "")
endif()
if(CIBUILDWHEEL)
  set(CIBUILDWHEEL 1)
else()
  set(CIBUILDWHEEL 0)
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
