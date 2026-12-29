# Target selection, optional backends and delivery modes.
option(BUILD_PY_IF "Build the Python runtime" OFF)
option(BUILD_CPP_IF "Build the native APIs and their clients" ON)
option(BUILD_NODEJS_IF "Build the Node.js interface" OFF)
option(ENABLE_IPI "Include i-PI in the Python package" OFF)
option(BUILD_TESTING "Build tests with coverage" OFF)
option(ENABLE_NATIVE_OPTIMIZATION "Optimize host code for the build machine"
       OFF)
option(USE_CUDA_TOOLKIT "Build CUDA kernels" OFF)
option(USE_ROCM_TOOLKIT "Build HIP kernels" OFF)
option(USE_MUSA_TOOLKIT "Build the MUSA kernel library for mp_31" OFF)
option(ENABLE_PYTORCH "Enable PyTorch" OFF)
option(DEEPMD_BYPASS_TORCH_CUDA_CHECK
       "Allow host-only PyTorch builds without nvcc" ON)
option(ENABLE_JAX "Enable JAX" OFF)
option(ENABLE_PADDLE "Enable Paddle" OFF)
option(ALLOW_NO_BACKEND "Build a backend-neutral library for runtime plugins"
       OFF)
option(DP_USING_C_API "Use the C interface for third-party clients" ON)
option(PACKAGE_C "Stage an independent C package with its runtime dependencies"
       OFF)
set(DEEPMD_C_ROOT
    ""
    CACHE PATH "Installed DeePMD C library prefix")

# A standalone native build installs the SDK by default.
if(NOT DEFINED DEEPMD_INSTALL_SDK)
  if(BUILD_PY_IF)
    set(DEEPMD_INSTALL_SDK OFF)
  else()
    set(DEEPMD_INSTALL_SDK ON)
  endif()
endif()
if(USE_MUSA_TOOLKIT)
  if(USE_CUDA_TOOLKIT
     OR USE_ROCM_TOOLKIT
     OR DEEPMD_C_ROOT)
    message(
      FATAL_ERROR
        "Build MUSA separately from CUDA, ROCm or imported C libraries.")
  endif()
  if(NOT (BUILD_CPP_IF OR BUILD_PY_IF))
    return()
  endif()
elseif(NOT (BUILD_CPP_IF OR BUILD_PY_IF))
  message(FATAL_ERROR "Select BUILD_CPP_IF or BUILD_PY_IF.")
endif()
if((DEEPMD_INSTALL_SDK
    OR PACKAGE_C
    OR ENABLE_IPI
    OR BUILD_NODEJS_IF
   )
   AND NOT BUILD_CPP_IF)
  message(
    FATAL_ERROR "The SDK, C package and native clients require BUILD_CPP_IF.")
endif()

if(DEEPMD_C_ROOT)
  if(NOT DP_USING_C_API
     OR NOT BUILD_CPP_IF
     OR BUILD_PY_IF
     OR PACKAGE_C)
    message(
      FATAL_ERROR
        "DEEPMD_C_ROOT requires a native client build with DP_USING_C_API=ON.")
  endif()
  # Imported binaries own their framework and accelerator dependencies.
  set(USE_CUDA_TOOLKIT OFF)
  set(USE_ROCM_TOOLKIT OFF)
  set(ENABLE_TENSORFLOW OFF)
  set(ENABLE_PYTORCH OFF)
  set(ENABLE_JAX OFF)
  set(ENABLE_PADDLE OFF)
  return()
endif()

if(USE_CUDA_TOOLKIT AND USE_ROCM_TOOLKIT)
  message(
    FATAL_ERROR "Select only one of USE_CUDA_TOOLKIT and USE_ROCM_TOOLKIT.")
endif()
if(INSTALL_TENSORFLOW)
  set(USE_TF_PYTHON_LIBS ON)
endif()
if(NOT DEFINED ENABLE_TENSORFLOW AND (USE_TF_PYTHON_LIBS OR TENSORFLOW_ROOT))
  set(ENABLE_TENSORFLOW ON)
endif()
if(NOT DEFINED ENABLE_TENSORFLOW)
  set(ENABLE_TENSORFLOW OFF)
endif()
if(ENABLE_TENSORFLOW)
  set(ENABLE_JAX ON)
  if(BUILD_PY_IF
     AND BUILD_CPP_IF
     AND NOT DEFINED USE_TF_PYTHON_LIBS)
    set(USE_TF_PYTHON_LIBS ON)
  endif()
endif()
if(NOT
   (BUILD_PY_IF
    OR ALLOW_NO_BACKEND
    OR ENABLE_TENSORFLOW
    OR ENABLE_PYTORCH
    OR ENABLE_JAX
    OR ENABLE_PADDLE))
  message(
    FATAL_ERROR
      "No backend is enabled. Enable a backend or set ALLOW_NO_BACKEND=ON for a backend-neutral installation."
  )
endif()
