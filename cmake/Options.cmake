# Target selection and delivery modes.
option(BUILD_PY_IF "Build the Python runtime" OFF)
option(BUILD_CPP_IF "Build the native APIs and their clients" ON)
option(BUILD_NODEJS_IF "Build the Node.js interface" OFF)
option(ENABLE_IPI "Include i-PI in the Python package" OFF)
option(BUILD_TESTING "Build the native test suite" OFF)
option(DEEPMD_ENABLE_COVERAGE "Instrument native host code for coverage" OFF)
option(ENABLE_NATIVE_OPTIMIZATION "Optimize host code for the build machine"
       OFF)
option(USE_CUDA_TOOLKIT "Build CUDA kernels" OFF)
option(USE_ROCM_TOOLKIT "Build HIP kernels" OFF)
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
if(NOT (BUILD_CPP_IF OR BUILD_PY_IF))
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
  # Imported binaries own their Torch and accelerator dependencies.
  set(USE_CUDA_TOOLKIT OFF)
  set(USE_ROCM_TOOLKIT OFF)
  set(ENABLE_PYTORCH OFF)
  return()
endif()

if(USE_CUDA_TOOLKIT AND USE_ROCM_TOOLKIT)
  message(
    FATAL_ERROR "Select only one of USE_CUDA_TOOLKIT and USE_ROCM_TOOLKIT.")
endif()

option(ENABLE_PYTORCH "Build the PyTorch operators and native model runtime" ON)
option(DEEPMD_BYPASS_TORCH_CUDA_CHECK
       "Skip CUDA compiler discovery for host-only PyTorch operators" ON)
