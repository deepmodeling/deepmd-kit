# Pin the entire LibTorch graph, including TorchConfig's nested Caffe2 lookup.
if(NOT Torch_DIR OR NOT EXISTS "${Torch_DIR}/TorchConfig.cmake")
  message(
    FATAL_ERROR "Set Torch_DIR to the directory containing TorchConfig.cmake.")
endif()
file(REAL_PATH "${Torch_DIR}" Torch_DIR)
file(REAL_PATH "${Torch_DIR}/../../.." torch_root)
function(check_torch_path path)
  file(REAL_PATH "${path}" resolved)
  cmake_path(IS_PREFIX torch_root "${resolved}" NORMALIZE matches)
  if(NOT matches)
    message(
      FATAL_ERROR
        "Torch_DIR selects ${torch_root}, but LibTorch uses ${resolved}. "
        "Use a fresh build directory and a single Torch installation.")
  endif()
endfunction()

# Check the selected distribution before Caffe2 can enable CUDA. CPU builds can
# ship CUDA headers and a machine without a driver can still build CUDA code.
if(EXISTS "${torch_root}/version.py")
  set(torch_metadata "${torch_root}/version.py")
  file(STRINGS "${torch_metadata}" version_line REGEX "^__version__ *=")
  string(REGEX MATCH "['\"]([^'\"]+)['\"]" match "${version_line}")
  set(torch_build "${CMAKE_MATCH_1}")
  file(STRINGS "${torch_metadata}" cuda_line REGEX "^cuda[: ]")
  if(cuda_line MATCHES "['\"]([0-9]+[.][0-9]+)['\"]")
    set(torch_cuda "${CMAKE_MATCH_1}")
  endif()
else()
  set(torch_metadata "${torch_root}/build-version")
  file(STRINGS "${torch_metadata}" torch_build LIMIT_COUNT 1)
  if(torch_build MATCHES "[+]cu([0-9]+)([0-9])$")
    set(torch_cuda "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
  endif()
endif()
set_property(
  DIRECTORY
  APPEND
  PROPERTY CMAKE_CONFIGURE_DEPENDS "${torch_metadata}")
if(NOT torch_build MATCHES "^2[.](13|14)[.][0-9]+([+].*)?$")
  message(
    FATAL_ERROR
      "Expected LibTorch 2.13.x or 2.14.x at ${torch_root}, got ${torch_build}."
  )
endif()
if(MSVC OR torch_build VERSION_GREATER_EQUAL "2.14")
  set(torch_standard 20)
else()
  set(torch_standard 17)
endif()

if(DEEPMD_NATIVE STREQUAL "nv")
  if(NOT torch_cuda)
    message(
      FATAL_ERROR "DEEPMD_NATIVE=nv requires CUDA LibTorch, got ${torch_build}."
    )
  endif()
  include("${CMAKE_CURRENT_LIST_DIR}/CUDA.cmake")
elseif(
  torch_cuda
  OR EXISTS
     "${torch_root}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}torch_cuda${CMAKE_SHARED_LIBRARY_SUFFIX}"
)
  message(
    FATAL_ERROR "DEEPMD_NATIVE=cpu requires CPU LibTorch, got ${torch_build}.")
endif()

# Caffe2 modifies language flags and architecture settings in its caller's
# scope. Keep its targets and link inputs, but compile our sources with our own
# flags.
block(PROPAGATE TORCH_LIBRARIES TORCH_CXX_FLAGS)
set(Caffe2_DIR "${torch_root}/share/cmake/Caffe2")
set(CMAKE_CXX_STANDARD "${torch_standard}")
find_package(Torch CONFIG REQUIRED PATHS "${Torch_DIR}" NO_DEFAULT_PATH)
if(NOT Torch_VERSION VERSION_EQUAL torch_build)
  message(
    FATAL_ERROR
      "TorchConfig reports ${Torch_VERSION}, but ${torch_metadata} reports ${torch_build}."
  )
endif()
check_torch_path("${Caffe2_CONFIG}")
foreach(path IN LISTS TORCH_INCLUDE_DIRS)
  check_torch_path("${path}")
endforeach()
foreach(target IN ITEMS torch torch_cpu c10 torch_cuda c10_cuda)
  if(TARGET ${target})
    get_target_property(path ${target} LOCATION)
    check_torch_path("${path}")
  endif()
endforeach()
foreach(entry IN ITEMS TORCH_LIBRARY c10_LIBRARY C10_CUDA_LIBRARY
                       kineto_LIBRARY CAFFE2_NVRTC_LIBRARY)
  if(${entry})
    check_torch_path("${${entry}}")
  endif()
endforeach()
if((torch_cuda AND NOT TARGET torch_cuda) OR (NOT torch_cuda AND TARGET
                                                                 torch_cuda))
  message(FATAL_ERROR "LibTorch targets disagree with ${torch_metadata}.")
endif()
endblock()

# Linking a std::string result tests the actual libstdc++ ABI of libtorch_cpu.
set(torch_abi null)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(torch_abi 1)
  if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=([01])")
    set(torch_abi "${CMAKE_MATCH_1}")
  endif()
  get_target_property(torch_cpu_library torch_cpu LOCATION)
  try_compile(
    abi_matches SOURCE_FROM_CONTENT
    abi.cc "#include <string>
     namespace at { std::string show_config(); }
     int main() { return at::show_config().empty(); }" NO_CACHE
    COMPILE_DEFINITIONS "-D_GLIBCXX_USE_CXX11_ABI=${torch_abi}"
    LINK_LIBRARIES "${torch_cpu_library}"
    OUTPUT_VARIABLE abi_log)
  if(NOT abi_matches)
    message(
      FATAL_ERROR
        "Cannot link LibTorch with _GLIBCXX_USE_CXX11_ABI=${torch_abi}.\n${abi_log}"
    )
  endif()
endif()
message(
  STATUS "LibTorch ${torch_build} at ${torch_root}, C++11 ABI ${torch_abi}")
