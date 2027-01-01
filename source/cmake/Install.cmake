# The default wheel install includes only Python runtime files, including
# editable rebuilds.
set(DEEPMD_SDK_COMPONENT COMPONENT sdk)
if(BUILD_PY_IF)
  list(APPEND DEEPMD_SDK_COMPONENT EXCLUDE_FROM_ALL)
endif()

if(DEEPMD_INSTALL_SDK)
  install(CODE [[list(LENGTH CMAKE_INSTALL_MANIFEST_FILES deepmd_sdk_begin)]]
          ${DEEPMD_SDK_COMPONENT})
endif()

# Isolated build dependencies are available to compilers but disappear after
# packaging. Keep them out of installed paths and public build metadata.
function(deepmd_delivery_paths output)
  set(paths ${ARGN})
  list(FILTER paths EXCLUDE REGEX
       "/(pip-build-env-|pip-install-|build-env-|[.]tmp)[^/]+/")
  list(REMOVE_DUPLICATES paths)
  set(${output}
      "${paths}"
      PARENT_SCOPE)
endfunction()

function(deepmd_install_runtime target)
  cmake_parse_arguments(PARSE_ARGV 1 install "EXPORT;PLUGIN;SDK_ONLY" "" "")
  set_property(GLOBAL APPEND PROPERTY DEEPMD_RUNTIME_TARGETS ${target})
  if(install_PLUGIN AND NOT install_SDK_ONLY)
    set_property(GLOBAL APPEND PROPERTY DEEPMD_BACKEND_PLUGIN_TARGETS ${target})
  endif()
  # MPI wrappers can inject a search path before the target's own origin.
  # Resolve colocated libraries first and retain MPI as an external dependency
  # for installations that do not bundle it.
  get_target_property(dependencies ${target} LINK_LIBRARIES)
  if(MPI::MPI_CXX IN_LIST dependencies)
    set_property(TARGET ${target} PROPERTY INSTALL_REMOVE_ENVIRONMENT_RPATH ON)
    if(DEEPMD_INSTALL_SDK OR BUILD_PY_IF)
      foreach(library IN LISTS MPI_CXX_LIBRARIES)
        if(IS_ABSOLUTE "${library}")
          get_filename_component(directory "${library}" DIRECTORY)
          set_property(
            TARGET ${target}
            APPEND
            PROPERTY INSTALL_RPATH "${directory}")
        endif()
      endforeach()
    endif()
  endif()
  get_target_property(paths ${target} INSTALL_RPATH)
  if(paths)
    deepmd_delivery_paths(paths ${paths})
    set_property(TARGET ${target} PROPERTY INSTALL_RPATH "${paths}")
  endif()
  if(BUILD_PY_IF AND NOT install_SDK_ONLY)
    install(
      TARGETS ${target}
      DESTINATION deepmd/lib
      COMPONENT python)
  endif()
  if(DEEPMD_INSTALL_SDK)
    if(install_EXPORT)
      set(export_target EXPORT ${PROJECT_NAME}Targets)
    endif()
    install(
      TARGETS ${target} ${export_target}
      DESTINATION lib
      ${DEEPMD_SDK_COMPONENT})
  endif()
endfunction()

function(deepmd_set_client_rpath target)
  if(DEEPMD_C_ROOT)
    deepmd_delivery_paths(paths ${BACKEND_LIBRARY_PATH} ${ARGN})
  else()
    deepmd_delivery_paths(paths ${ARGN} ${BACKEND_LIBRARY_PATH})
  endif()
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${paths}")
endfunction()
