# The default wheel install includes only Python runtime files, including
# editable rebuilds.
set(DEEPMD_SDK_COMPONENT COMPONENT sdk)
if(BUILD_PY_IF)
  list(APPEND DEEPMD_SDK_COMPONENT EXCLUDE_FROM_ALL)
endif()

if(DEEPMD_INSTALL_SDK)
  # A reused build tree can install clients beside its own earlier SDK.
  if(DEEPMD_C_ROOT)
    set(manifest_name client_manifest.txt)
  else()
    set(manifest_name sdk_manifest.txt)
  endif()
  install(CODE "set(deepmd_manifest [[${PROJECT_BINARY_DIR}/${manifest_name}]])"
          ${DEEPMD_SDK_COMPONENT})
  install(
    CODE [[
      list(LENGTH CMAKE_INSTALL_MANIFEST_FILES deepmd_sdk_begin)
      # Preserve the physical destination even when a prefix alias changes.
      # A symlink installed by the SDK is itself an owned file.
      function(deepmd_installed_path path output)
        get_filename_component(parent "${path}" DIRECTORY)
        get_filename_component(name "${path}" NAME)
        file(REAL_PATH "$ENV{DESTDIR}${parent}" directory)
        set(${output} "${directory}/${name}" PARENT_SCOPE)
      endfunction()
    ]]
    ${DEEPMD_SDK_COMPONENT})
  if(DEEPMD_C_ROOT)
    # Check every requested client component before installing the first one.
    set(client_check "${PROJECT_BINARY_DIR}/generated/client-$<CONFIG>.cmake")
    install(SCRIPT "${client_check}" ${DEEPMD_SDK_COMPONENT})
  endif()
endif()

# Wheels resolve dependencies in the destination environment. Native installs
# may reference external SDKs but never temporary build environments.
function(deepmd_delivery_paths output)
  set(paths ${ARGN})
  if(SKBUILD)
    list(FILTER paths EXCLUDE REGEX "^(/|[A-Za-z]:/)")
  else()
    list(FILTER paths EXCLUDE REGEX
         "/(pip-build-env-|pip-install-|build-env-|[.]tmp)[^/]+/")
  endif()
  list(REMOVE_DUPLICATES paths)
  set(${output}
      "${paths}"
      PARENT_SCOPE)
endfunction()

# Install metadata with the actual destination supplied to cmake --install. The
# first pass substitutes build properties and leaves the prefix token.
function(deepmd_install_config template output destination)
  if(output MATCHES "[.]h$")
    set(escape ESCAPE_QUOTES)
  endif()
  # An at sign in a Git ref is literal even when it encloses a variable name in
  # the second pass that binds the installation prefix.
  foreach(ref IN ITEMS GIT_BRANCH GIT_SUMM)
    string(REPLACE "@" "@deepmd_at@" ${ref} "${${ref}}")
  endforeach()
  configure_file("${template}" "${output}.in" @ONLY ${escape})
  install(CODE "set(deepmd_at \"@\")
          configure_file(\"${output}.in\" \"${output}\" @ONLY ${escape})"
          ${ARGN})
  install(
    FILES "${output}"
    DESTINATION "${destination}"
    ${ARGN})
endfunction()

function(deepmd_runtime_paths target cudart)
  # Prefer the libraries shipped beside the consuming target. A wheel uses the
  # Torch package in the same environment as the installed module.
  if(APPLE)
    set(origin "@loader_path")
  else()
    set(origin "$ORIGIN")
  endif()
  get_target_property(dependencies ${target} LINK_LIBRARIES)
  get_property(
    paths
    TARGET ${target}
    PROPERTY INSTALL_RPATH)
  list(PREPEND paths "${origin}")
  set(cuda_torch FALSE)
  if(torch IN_LIST dependencies)
    set(cuda_torch "${DEEPMD_PT_CUDA}")
    if(BUILD_PY_IF)
      list(APPEND paths "${origin}/../../torch/lib")
    endif()
    list(APPEND paths "${PyTorch_LIBRARY_PATH}")
  endif()

  # RUNPATH applies only to direct dependencies. A wheel can ship the CUDA core
  # and its runtime loader alongside CPU-only PyTorch operators.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (cuda_torch OR cudart))
    set(subdirs "")
    if(CUDAToolkit_VERSION_MAJOR EQUAL 13)
      set(subdirs "nvidia/cu13/lib")
    elseif(CUDAToolkit_VERSION_MAJOR EQUAL 12)
      set(subdirs "nvidia/cuda_runtime/lib")
      if(cuda_torch)
        list(APPEND subdirs "nvidia/cublas/lib" "nvidia/cufft/lib")
      endif()
    endif()
    foreach(subdir IN LISTS subdirs)
      if(BUILD_PY_IF)
        list(APPEND paths "${origin}/../../${subdir}")
      endif()
      if(cuda_torch)
        get_filename_component(
          directory "${PyTorch_LIBRARY_PATH}/../../${subdir}" ABSOLUTE)
        if(IS_DIRECTORY "${directory}")
          list(APPEND paths "${directory}")
        endif()
      endif()
    endforeach()
  endif()
  if(cudart)
    list(APPEND paths "${CUDAToolkit_LIBRARY_DIR}")
  endif()

  # MPI wrappers can inject a search path before the target's own origin.
  # Resolve colocated libraries first and retain MPI as an external dependency.
  if(MPI::MPI_CXX IN_LIST dependencies)
    set_property(TARGET ${target} PROPERTY INSTALL_REMOVE_ENVIRONMENT_RPATH ON)
    if(SKBUILD AND NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CIBUILDWHEEL))
      # From lib/pythonX.Y/site-packages/deepmd/lib to the environment's lib.
      # auditwheel drops RUNPATH entries outside the wheel root; repaired Linux
      # wheels resolve mpich from package metadata at runtime instead.
      list(APPEND paths "${origin}/../../../..")
    endif()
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
  cmake_parse_arguments(PARSE_ARGV 1 install "EXPORT;CUDART" "" "")
  set_property(GLOBAL APPEND PROPERTY DEEPMD_RUNTIME_TARGETS ${target})
  deepmd_runtime_paths(${target} ${install_CUDART})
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
  deepmd_delivery_paths(paths ${ARGN} ${DEEPMD_C_LIBRARY_DIR})
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${paths}")
endfunction()
