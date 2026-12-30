# Resolve the headers, client library and optional device bindings from one
# prefix.
set(DEEPMD_INCLUDE_C_DIR "${DEEPMD_C_ROOT}/include")
foreach(header IN ITEMS c_api.h deepmd.hpp tensor.h canonical_graph.h)
  if(NOT EXISTS "${DEEPMD_INCLUDE_C_DIR}/deepmd/${header}")
    message(FATAL_ERROR "Missing ${DEEPMD_INCLUDE_C_DIR}/deepmd/${header}")
  endif()
endforeach()
find_library(
  _deepmd_c_library
  NAMES ${LIB_DEEPMD_C}
  PATHS "${DEEPMD_C_ROOT}/lib" "${DEEPMD_C_ROOT}/lib64"
  NO_DEFAULT_PATH NO_CACHE REQUIRED)
get_filename_component(BACKEND_LIBRARY_PATH "${_deepmd_c_library}" DIRECTORY)
set(BACKEND_INCLUDE_DIRS "${DEEPMD_INCLUDE_C_DIR}")
add_library(${LIB_DEEPMD_C} SHARED IMPORTED GLOBAL)
set_target_properties(
  ${LIB_DEEPMD_C}
  PROPERTIES IMPORTED_LINK_INTERFACE_LANGUAGES "C"
             IMPORTED_LOCATION "${_deepmd_c_library}"
             INTERFACE_INCLUDE_DIRECTORIES "${DEEPMD_INCLUDE_C_DIR}/deepmd")
if(EXISTS "${DEEPMD_INCLUDE_C_DIR}/deepmd/canonical_binding.h"
   AND EXISTS "${DEEPMD_INCLUDE_C_DIR}/deepmd/canonical_profile.h")
  find_library(
    _binding_library
    NAMES ${LIB_DEEPMD}
    PATHS "${BACKEND_LIBRARY_PATH}"
    NO_DEFAULT_PATH NO_CACHE)
  if(_binding_library)
    add_library(${LIB_DEEPMD} SHARED IMPORTED GLOBAL)
    set_target_properties(
      ${LIB_DEEPMD}
      PROPERTIES IMPORTED_LOCATION "${_binding_library}"
                 INTERFACE_INCLUDE_DIRECTORIES "${DEEPMD_INCLUDE_C_DIR}/deepmd")
  endif()
endif()
