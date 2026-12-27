# Locate TensorFlow headers, the framework library, and (for C++ builds) the
# TensorFlow C++ runtime. Explicit paths take precedence over discovery. Results
# from the current prefix must not become hints for the next build.
set(_tf_roots ${TENSORFLOW_ROOT})
if(TENSORFLOW_ROOT AND (BUILD_PY_IF OR USE_TF_PYTHON_LIBS))
  list(APPEND _tf_roots "${TENSORFLOW_ROOT}/../tensorflow_core")
elseif(BUILD_CPP_IF AND NOT USE_TF_PYTHON_LIBS)
  if(TENSORFLOW_ROOT)
    string(REPLACE "/lib64/" "/lib/" _tf_root_lib "${TENSORFLOW_ROOT}")
    list(APPEND _tf_roots "${_tf_root_lib}")
  else()
    list(APPEND _tf_roots /usr /usr/local)
  endif()
endif()

find_path(
  TensorFlow_INCLUDE_DIRS
  NAMES tensorflow/core/public/session.h tensorflow/core/platform/env.h
        tensorflow/core/framework/op.h tensorflow/core/framework/op_kernel.h
        tensorflow/core/framework/shape_inference.h
  PATHS ${_tf_roots}
  PATH_SUFFIXES include
  NO_DEFAULT_PATH NO_CACHE)

# Versioned libraries from the Python distribution do not necessarily have
# unversioned symlinks. Keep these suffixes local to TensorFlow.
block(PROPAGATE TensorFlowFramework_LIBRARY TensorFlow_LIBRARY
      TensorFlow_LIBRARY_tensorflow_cc TENSORFLOW_LINK_LIBPYTHON)
if(APPLE)
  list(APPEND CMAKE_FIND_LIBRARY_SUFFIXES .2.dylib)
elseif(NOT WIN32)
  list(APPEND CMAKE_FIND_LIBRARY_SUFFIXES .so.1 .so.2)
endif()

if(WIN32)
  set(_framework _pywrap_tensorflow_internal)
  set(_framework_dir python)
else()
  set(_framework tensorflow_framework)
  set(_framework_dir lib)
endif()
if(NOT TensorFlowFramework_LIBRARY)
  find_library(
    TensorFlowFramework_LIBRARY_${_framework}
    NAMES ${_framework}
    PATHS ${_tf_roots}
    PATH_SUFFIXES ${_framework_dir}
    NO_DEFAULT_PATH NO_CACHE)
  set(TensorFlowFramework_LIBRARY
      "${TensorFlowFramework_LIBRARY_${_framework}}")
endif()

set(TENSORFLOW_LINK_LIBPYTHON FALSE)
if(TensorFlow_LIBRARY)
  set(TensorFlow_LIBRARY_tensorflow_cc "${TensorFlow_LIBRARY}")
elseif(BUILD_CPP_IF OR NOT TENSORFLOW_VERSION)
  find_library(
    TensorFlow_LIBRARY_tensorflow_cc
    NAMES tensorflow_cc
    PATHS ${_tf_roots}
    PATH_SUFFIXES lib
    NO_DEFAULT_PATH NO_CACHE)
endif()
if(BUILD_CPP_IF)
  if(USE_TF_PYTHON_LIBS AND NOT TensorFlow_LIBRARY_tensorflow_cc)
    # Older Python distributions expose the C++ API through this module.
    if(WIN32)
      set(_pywrap _pywrap_tensorflow_internal.lib)
    else()
      set(_pywrap _pywrap_tensorflow_internal${CMAKE_SHARED_MODULE_SUFFIX})
    endif()
    find_library(
      TensorFlow_LIBRARY_${_pywrap}
      NAMES ${_pywrap}
      PATHS ${_tf_roots}
      PATH_SUFFIXES python
      NO_DEFAULT_PATH NO_CACHE)
    set(TensorFlow_LIBRARY_tensorflow_cc "${TensorFlow_LIBRARY_${_pywrap}}")
    set(TENSORFLOW_LINK_LIBPYTHON TRUE)
  endif()
  set(TensorFlow_LIBRARY "${TensorFlow_LIBRARY_tensorflow_cc}")
endif()
endblock()

set(_tf_required TensorFlow_INCLUDE_DIRS TensorFlowFramework_LIBRARY)
if(BUILD_CPP_IF)
  list(APPEND _tf_required TensorFlow_LIBRARY)
endif()
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(
  tensorflow
  REQUIRED_VARS ${_tf_required} REASON_FAILURE_MESSAGE
                "Set TENSORFLOW_ROOT to the TensorFlow installation.")
set(TensorFlow_FOUND ${tensorflow_FOUND})
if(NOT TensorFlow_FOUND)
  return()
endif()

get_filename_component(TensorFlowFramework_LIBRARY_PATH
                       "${TensorFlowFramework_LIBRARY}" DIRECTORY)
set(TensorFlow_LIBRARY_PATH "${TensorFlowFramework_LIBRARY_PATH}")
if(BUILD_CPP_IF)
  get_filename_component(_tf_cc_dir "${TensorFlow_LIBRARY}" DIRECTORY)
  list(PREPEND TensorFlow_LIBRARY_PATH "${_tf_cc_dir}")
  list(REMOVE_DUPLICATES TensorFlow_LIBRARY_PATH)
endif()

# Some TensorFlow distributions use external protobuf. Prefer the library loaded
# by the framework and its matching headers over another installation.
find_path(
  TensorFlow_INCLUDE_DIRS_GOOGLE
  NAMES google/protobuf/type.pb.h
  PATHS ${TensorFlow_INCLUDE_DIRS}
  NO_DEFAULT_PATH NO_CACHE)
if(NOT TensorFlow_INCLUDE_DIRS_GOOGLE)
  block(PROPAGATE TensorFlow_INCLUDE_DIRS_GOOGLE Protobuf_LIBRARY)
  if(NOT Protobuf_LIBRARY)
    file(TO_CMAKE_PATH "$ENV{LD_LIBRARY_PATH}" _ld_library_dirs)
    file(
      GET_RUNTIME_DEPENDENCIES
      RESOLVED_DEPENDENCIES_VAR
      _tf_dependencies
      UNRESOLVED_DEPENDENCIES_VAR
      _tf_unresolved
      LIBRARIES
      "${TensorFlowFramework_LIBRARY}"
      DIRECTORIES
      ${_ld_library_dirs})
    foreach(lib IN LISTS _tf_dependencies)
      if(lib MATCHES "protobuf[.]")
        set(Protobuf_LIBRARY "${lib}")
        break()
      endif()
    endforeach()
  endif()

  # Support both <prefix>/lib and <prefix>/lib/<triplet>.
  if(Protobuf_LIBRARY)
    get_filename_component(_lib_dir "${Protobuf_LIBRARY}" DIRECTORY)
    find_path(
      Protobuf_INCLUDE_DIR
      NAMES google/protobuf/service.h
      PATHS "${_lib_dir}/../include" "${_lib_dir}/../../include"
      NO_DEFAULT_PATH NO_CACHE)
  endif()
  # FindProtobuf caches release and debug libraries separately. Keep only the
  # caller's overrides when the next configure selects another prefix.
  get_cmake_property(_cache_before_protobuf CACHE_VARIABLES)
  find_package(Protobuf REQUIRED)
  set(TensorFlow_INCLUDE_DIRS_GOOGLE "${Protobuf_INCLUDE_DIRS}")
  set(Protobuf_LIBRARY "${Protobuf_LIBRARIES}")
  get_cmake_property(_protobuf_cache CACHE_VARIABLES)
  list(FILTER _protobuf_cache INCLUDE REGEX "^Protobuf_")
  foreach(entry IN LISTS _protobuf_cache)
    if(NOT entry IN_LIST _cache_before_protobuf)
      unset(${entry} CACHE)
    endif()
  endforeach()
  endblock()
endif()
list(APPEND TensorFlow_INCLUDE_DIRS ${TensorFlow_INCLUDE_DIRS_GOOGLE})
list(TRANSFORM TensorFlow_INCLUDE_DIRS REPLACE "/$" "")
list(REMOVE_DUPLICATES TensorFlow_INCLUDE_DIRS)

if(NOT TENSORFLOW_VERSION)
  # TF_Version is exported by libtensorflow_cc even for Python-only builds.
  set(_tf_version_libs "${TensorFlowFramework_LIBRARY}")
  if(TensorFlow_LIBRARY_tensorflow_cc)
    list(APPEND _tf_version_libs "${TensorFlow_LIBRARY_tensorflow_cc}")
  endif()
  if(TENSORFLOW_LINK_LIBPYTHON)
    list(APPEND _tf_version_libs ${Python_LIBRARIES})
  endif()
  try_run(
    _tf_version_result _tf_version_compiled SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/tf_version.cpp" NO_CACHE
    CMAKE_FLAGS
      "-DINCLUDE_DIRECTORIES:STRING=${TensorFlow_INCLUDE_DIRS}"
      LINK_LIBRARIES
      ${_tf_version_libs}
      RUN_OUTPUT_STDOUT_VARIABLE
      TENSORFLOW_VERSION
      RUN_OUTPUT_STDERR_VARIABLE
      _tf_version_error
    COMPILE_OUTPUT_VARIABLE _tf_version_output)
  if(NOT _tf_version_compiled)
    message(
      FATAL_ERROR
        "Cannot compile TensorFlow version probe:\n${_tf_version_output}")
  elseif(NOT _tf_version_result STREQUAL "0")
    message(
      FATAL_ERROR
        "TensorFlow version probe failed (${_tf_version_result}): ${_tf_version_error}"
    )
  endif()
endif()

if(TENSORFLOW_VERSION VERSION_GREATER_EQUAL 2.10)
  set(_tf_standard 17)
elseif(TENSORFLOW_VERSION VERSION_GREATER_EQUAL 2.7)
  set(_tf_standard 14)
else()
  set(_tf_standard 11)
endif()
if(CMAKE_CXX_STANDARD GREATER _tf_standard)
  set(_tf_standard ${CMAKE_CXX_STANDARD})
endif()

if(MSVC OR APPLE)
  set(OP_CXX_ABI 0)
elseif(NOT DEFINED OP_CXX_ABI)
  if(TENSORFLOW_VERSION VERSION_GREATER_EQUAL 2.9)
    # Since TensorFlow 2.9 there is no tf_cxx11_abi_flag(). Probe both variants
    # against the selected framework and the consumer's standard.
    foreach(abi IN ITEMS 0 1)
      try_compile(
        _tf_abi_${abi} SOURCES
        "${CMAKE_CURRENT_LIST_DIR}/test_cxx_abi.cpp" NO_CACHE CXX_STANDARD
        ${_tf_standard}
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${TensorFlow_INCLUDE_DIRS}"
        COMPILE_DEFINITIONS -D_GLIBCXX_USE_CXX11_ABI=${abi}
        LINK_LIBRARIES "${TensorFlowFramework_LIBRARY}"
        OUTPUT_VARIABLE _tf_abi_output_${abi})
    endforeach()
    if(_tf_abi_1 AND _tf_abi_0)
      message(
        WARNING
          "Both TensorFlow C++ ABI probes succeeded. Using _GLIBCXX_USE_CXX11_ABI=1."
      )
    endif()
    if(_tf_abi_1)
      set(OP_CXX_ABI 1)
    elseif(_tf_abi_0)
      set(OP_CXX_ABI 0)
    else()
      message(
        FATAL_ERROR
          "TensorFlow C++ ABI probes failed for ${TensorFlowFramework_LIBRARY}:\n"
          "ABI 0: ${_tf_abi_output_0}\nABI 1: ${_tf_abi_output_1}")
    endif()
  else()
    try_run(
      _tf_abi_result
      _tf_abi_compiled
      SOURCES
      "${CMAKE_CURRENT_LIST_DIR}/tf_cxx_abi.cpp"
      NO_CACHE
      CXX_STANDARD
      ${_tf_standard}
      CMAKE_FLAGS
        "-DINCLUDE_DIRECTORIES:STRING=${TensorFlow_INCLUDE_DIRS}"
        LINK_LIBRARIES
        "${TensorFlowFramework_LIBRARY}"
        RUN_OUTPUT_STDOUT_VARIABLE
        OP_CXX_ABI
        RUN_OUTPUT_STDERR_VARIABLE
        _tf_abi_error
      COMPILE_OUTPUT_VARIABLE _tf_abi_output)
    if(NOT _tf_abi_compiled)
      message(
        FATAL_ERROR "Cannot compile TensorFlow ABI probe:\n${_tf_abi_output}")
    elseif(NOT _tf_abi_result STREQUAL "0")
      message(
        FATAL_ERROR
          "TensorFlow ABI probe failed (${_tf_abi_result}): ${_tf_abi_error}")
    endif()
  endif()
endif()
message(STATUS "TensorFlow ${TENSORFLOW_VERSION}, C++ ABI ${OP_CXX_ABI}")

# TensorFlow 2.20 and later require consumers to define these macros.
set(_tf_definitions "_GLIBCXX_USE_CXX11_ABI=${OP_CXX_ABI}")
if(TENSORFLOW_VERSION VERSION_GREATER_EQUAL 2.20
   AND TENSORFLOW_VERSION MATCHES "^([0-9]+)[.]([0-9]+)[.]([0-9]+)")
  list(APPEND _tf_definitions "TF_MAJOR_VERSION=${CMAKE_MATCH_1}"
       "TF_MINOR_VERSION=${CMAKE_MATCH_2}" "TF_PATCH_VERSION=${CMAKE_MATCH_3}")
endif()

function(_tensorflow_import target library)
  add_library(${target} SHARED IMPORTED GLOBAL)
  if(WIN32)
    set_property(TARGET ${target} PROPERTY IMPORTED_IMPLIB "${library}")
    if(USE_TF_PYTHON_LIBS)
      string(REGEX REPLACE "[.]lib$" ".pyd" library "${library}")
    else()
      string(REGEX REPLACE "[.]lib$" ".dll" library "${library}")
    endif()
  endif()
  set_property(TARGET ${target} PROPERTY IMPORTED_LOCATION "${library}")
  target_include_directories(${target} INTERFACE ${TensorFlow_INCLUDE_DIRS})
  target_compile_definitions(${target} INTERFACE ${_tf_definitions})
  target_compile_features(${target} INTERFACE cxx_std_${_tf_standard})
  if(MSVC)
    target_compile_options(
      ${target} INTERFACE /W0 /Zc:__cplusplus /D_USE_MATH_DEFINES
                          /d2ReducedOptimizeHugeFunctions)
    if(TENSORFLOW_VERSION VERSION_GREATER_EQUAL 2.4)
      target_compile_options(${target} INTERFACE /Zc:preprocessor)
    endif()
  endif()
endfunction()

_tensorflow_import(TensorFlow::tensorflow_framework
                   "${TensorFlowFramework_LIBRARY}")
if(Protobuf_LIBRARY)
  target_link_libraries(TensorFlow::tensorflow_framework
                        INTERFACE ${Protobuf_LIBRARY})
endif()
if(BUILD_CPP_IF)
  _tensorflow_import(TensorFlow::tensorflow_cc "${TensorFlow_LIBRARY}")
  if(TENSORFLOW_LINK_LIBPYTHON)
    target_link_libraries(TensorFlow::tensorflow_cc
                          INTERFACE ${Python_LIBRARIES})
    target_include_directories(TensorFlow::tensorflow_cc
                               INTERFACE ${Python_INCLUDE_DIRS})
  endif()
endif()
