if(BUILD_CPP_IF AND USE_TF_PYTHON_LIBS)
  if("$ENV{CIBUILDWHEEL}" STREQUAL "1")
    set(Python_LIBRARIES "${Python_LIBRARY}")
    set(Python_INCLUDE_DIRS "${PYTHON_INCLUDE_DIR}")
  else()
    find_package(
      Python
      COMPONENTS Interpreter Development
      REQUIRED)
  endif()

  if(INSTALL_TENSORFLOW)
    if(NOT TENSORFLOW_ROOT)
      set(TENSORFLOW_ROOT "${CMAKE_INSTALL_PREFIX}")
    endif()
    if(USE_CUDA_TOOLKIT)
      set(_tf_package tensorflow)
    else()
      set(_tf_package tensorflow-cpu)
    endif()
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m pip install ${_tf_package} --no-deps
              "--target=${TENSORFLOW_ROOT}" COMMAND_ERROR_IS_FATAL ANY)
    set(TENSORFLOW_ROOT "${TENSORFLOW_ROOT}/tensorflow")
  elseif(
    NOT TENSORFLOW_ROOT
    AND NOT CMAKE_CROSSCOMPILING
    AND NOT SKBUILD)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -c
              "import tensorflow; print(tensorflow.sysconfig.get_lib())"
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      OUTPUT_VARIABLE TENSORFLOW_ROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  endif()
endif()

if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()
find_package(tensorflow REQUIRED MODULE)
list(APPEND BACKEND_LIBRARY_PATH ${TensorFlow_LIBRARY_PATH})
list(APPEND BACKEND_INCLUDE_DIRS ${TensorFlow_INCLUDE_DIRS})
