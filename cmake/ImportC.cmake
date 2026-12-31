# Resolve the headers, client library and optional device bindings from one
# prefix.
set(DEEPMD_INCLUDE_C_DIR "${DEEPMD_C_ROOT}/include")
foreach(header IN LISTS DEEPMD_C_HEADERS)
  if(NOT EXISTS "${DEEPMD_INCLUDE_C_DIR}/deepmd/${header}")
    message(FATAL_ERROR "Missing ${DEEPMD_INCLUDE_C_DIR}/deepmd/${header}")
  endif()
endforeach()
find_library(
  _deepmd_c_library
  NAMES ${LIB_DEEPMD_C}
  PATHS "${DEEPMD_C_ROOT}/lib" "${DEEPMD_C_ROOT}/lib64"
  NO_DEFAULT_PATH NO_CACHE REQUIRED)
get_filename_component(DEEPMD_C_LIBRARY_DIR "${_deepmd_c_library}" DIRECTORY)
add_library(${LIB_DEEPMD_C} SHARED IMPORTED GLOBAL)
set_target_properties(
  ${LIB_DEEPMD_C}
  PROPERTIES IMPORTED_LINK_INTERFACE_LANGUAGES "C"
             IMPORTED_LOCATION "${_deepmd_c_library}"
             INTERFACE_COMPILE_FEATURES "${DEEPMD_C_COMPILE_FEATURES}"
             INTERFACE_INCLUDE_DIRECTORIES
             "${DEEPMD_INCLUDE_C_DIR};${DEEPMD_INCLUDE_C_DIR}/deepmd")
if(EXISTS "${DEEPMD_INCLUDE_C_DIR}/deepmd/canonical_binding.h"
   AND EXISTS "${DEEPMD_INCLUDE_C_DIR}/deepmd/canonical_profile.h")
  find_library(
    _binding_library
    NAMES ${LIB_DEEPMD}
    PATHS "${DEEPMD_C_LIBRARY_DIR}"
    NO_DEFAULT_PATH NO_CACHE)
  if(_binding_library)
    add_library(${LIB_DEEPMD} SHARED IMPORTED GLOBAL)
    set_target_properties(
      ${LIB_DEEPMD}
      PROPERTIES IMPORTED_LOCATION "${_binding_library}"
                 INTERFACE_INCLUDE_DIRECTORIES
                 "${DEEPMD_INCLUDE_C_DIR};${DEEPMD_INCLUDE_C_DIR}/deepmd")
  endif()
endif()
