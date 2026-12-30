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

# Install metadata with the actual destination supplied to cmake --install. The
# first pass substitutes build properties and leaves the prefix token.
function(deepmd_install_config template output destination)
  configure_file("${template}" "${output}.in" @ONLY)
  install(CODE "configure_file(\"${output}.in\" \"${output}\" @ONLY)" ${ARGN})
  install(
    FILES "${output}"
    DESTINATION "${destination}"
    ${ARGN})
endfunction()

function(deepmd_runtime_paths target)
  # Only the operators, execution library and their direct tests link Torch.
  get_target_property(dependencies ${target} LINK_LIBRARIES)
  get_property(
    paths
    TARGET ${target}
    PROPERTY INSTALL_RPATH)
  if(torch IN_LIST dependencies)
    list(APPEND paths "${PyTorch_LIBRARY_PATH}")
  endif()
  # MPI wrappers can inject a search path before the target's own origin.
  # Resolve colocated libraries first and retain MPI as an external dependency.
  if(MPI::MPI_CXX IN_LIST dependencies)
    set_property(TARGET ${target} PROPERTY INSTALL_REMOVE_ENVIRONMENT_RPATH ON)
    foreach(library IN LISTS MPI_CXX_LIBRARIES)
      if(IS_ABSOLUTE "${library}")
        get_filename_component(directory "${library}" DIRECTORY)
        list(APPEND paths "${directory}")
      endif()
    endforeach()
  endif()
  deepmd_delivery_paths(paths ${paths})
  set_property(TARGET ${target} PROPERTY INSTALL_RPATH "${paths}")
endfunction()

function(deepmd_install_runtime target)
  cmake_parse_arguments(PARSE_ARGV 1 install "EXPORT" "" "")
  set_property(GLOBAL APPEND PROPERTY DEEPMD_RUNTIME_TARGETS ${target})
  deepmd_runtime_paths(${target})
  if(BUILD_PY_IF)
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
  deepmd_delivery_paths(paths ${DEEPMD_C_LIBRARY_DIR} ${ARGN})
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${paths}")
endfunction()
