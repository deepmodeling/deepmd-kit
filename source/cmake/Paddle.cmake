# Paddle 3.0 inference distributions have the same directory layout. Keep the
# download identity in the build tree and reserve PADDLE_INFERENCE_DIR in the
# CMake cache for an explicit installation.
set(PADDLE_INFERENCE_DIR
    ""
    CACHE PATH "Paddle inference installation directory")
if(NOT PADDLE_INFERENCE_DIR)
  if(NOT USE_CUDA_TOOLKIT)
    set(_paddle_build Cpu_Mkl_Avx_D1)
    set(_paddle_sha256
        6adeccb3920e92ddea3e7f36eee770bc10f7b51bab63ed96b9bbade47951de30)
  elseif(CUDAToolkit_VERSION_MAJOR EQUAL 11)
    set(_paddle_build Cuda118_cudnn897_Trt8616_D1)
    set(_paddle_sha256
        89963f601a3469270080cca076327da1e6c5e8f0c0ee3aa5e0e0371b2b8c2cb7)
  elseif(CUDAToolkit_VERSION_MAJOR EQUAL 12)
    set(_paddle_build Cuda126_cudnn951_Trt105018_D1)
    set(_paddle_sha256
        5318eb879f4930d4b08e52c5e040c0b4b96d4afae62bf57bcae031fff0396551)
  else()
    message(
      FATAL_ERROR
        "Paddle inference downloads require CUDA 11 or 12, found ${CUDAToolkit_VERSION}. Set PADDLE_INFERENCE_DIR for a custom build."
    )
  endif()

  include(FetchContent)
  FetchContent_Declare(
    paddle_inference
    URL "https://paddle-qa.bj.bcebos.com/paddle-pipeline/GITHUB_Docker_Compile_Test_${_paddle_build}/6ed5dd3833c32c3b21e14b1fb1a71f5a535a0fcc/paddle_inference.tgz"
    URL_HASH SHA256=${_paddle_sha256}
    SOURCE_DIR "${CMAKE_BINARY_DIR}/paddle_inference_install_dir" SOURCE_SUBDIR
    paddle/include)
  FetchContent_MakeAvailable(paddle_inference)
  set(PADDLE_INFERENCE_DIR "${paddle_inference_SOURCE_DIR}")
endif()

set(PADDLE_LIBRARIES
    "${PADDLE_INFERENCE_DIR}/paddle/lib/libpaddle_inference.so")
set(PADDLE_LIB_THIRD_PARTY_PATH "${PADDLE_INFERENCE_DIR}/third_party/install")
set(PADDLE_LIBRARY_PATH
    "${PADDLE_INFERENCE_DIR}/paddle/lib"
    "${PADDLE_LIB_THIRD_PARTY_PATH}/onednn/lib"
    "${PADDLE_LIB_THIRD_PARTY_PATH}/mklml/lib")
set(PADDLE_INCLUDE_DIRS "${PADDLE_INFERENCE_DIR}"
                        "${PADDLE_INFERENCE_DIR}/paddle/include")
foreach(dependency IN ITEMS protobuf glog gflags xxhash)
  list(APPEND PADDLE_INCLUDE_DIRS
       "${PADDLE_LIB_THIRD_PARTY_PATH}/${dependency}/include")
endforeach()

add_library(Paddle::inference SHARED IMPORTED)
set_target_properties(Paddle::inference PROPERTIES IMPORTED_LOCATION
                                                   "${PADDLE_LIBRARIES}")
target_include_directories(Paddle::inference INTERFACE ${PADDLE_INCLUDE_DIRS})
list(APPEND BACKEND_INCLUDE_DIRS ${PADDLE_INCLUDE_DIRS})
list(APPEND BACKEND_LIBRARY_PATH ${PADDLE_LIBRARY_PATH})
