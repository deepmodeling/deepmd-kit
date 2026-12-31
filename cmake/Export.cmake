include(CMakePackageConfigHelpers)
set(targets_export_name ${PROJECT_NAME}Targets)
set(generated_dir "${PROJECT_BINARY_DIR}/generated")
set(cmake_files_install_dir "lib/cmake/${PROJECT_NAME}")
set(version_name "${PROJECT_NAME}ConfigVersion.cmake")
set(version_file "${generated_dir}/${version_name}")
set(config_file "${generated_dir}/${PROJECT_NAME}Config.cmake")
set(licenses_dir "share/licenses/DeePMD")
set(licenses "${PROJECT_SOURCE_DIR}/LICENSE"
             "${DEEPMD_CPP_SOURCE_DIR}/third_party/json.LICENSE")
configure_package_config_file(cmake/Config.cmake.in "${config_file}"
                              INSTALL_DESTINATION "${cmake_files_install_dir}")

# Imported packages retain their own compatibility policy.
set(package_version "0.0.0")
if(DEEPMD_C_ROOT)
  set(imported_dir "${DEEPMD_C_LIBRARY_DIR}/cmake/${PROJECT_NAME}")
  set(imported_version "${imported_dir}/${version_name}")
elseif(SKBUILD_PROJECT_VERSION)
  set(package_version "${SKBUILD_PROJECT_VERSION}")
elseif(GIT_SUMM MATCHES "^v?([0-9]+[.][0-9]+[.][0-9]+)")
  set(package_version "${CMAKE_MATCH_1}")
endif()
if(DEEPMD_C_ROOT AND EXISTS "${imported_version}")
  configure_file("${imported_version}" "${version_file}" COPYONLY)
else()
  write_basic_package_version_file(
    "${version_file}"
    VERSION "${package_version}"
    COMPATIBILITY AnyNewerVersion)
endif()

if(DEEPMD_INSTALL_SDK)
  if(DEEPMD_C_ROOT)
    set(imported_targets "${generated_dir}/${targets_export_name}.cmake")
    configure_file(cmake/DeePMDImportedTargets.cmake.in "${imported_targets}"
                   @ONLY)
    if(TARGET deepmd_lmp)
      set(plugin_files
          "lib/$<TARGET_FILE_NAME:deepmd_lmp>;lib/deepmd_lmp/dpplugin.so")
    endif()
    configure_file(cmake/ClientInstall.cmake.in
                   "${generated_dir}/client.cmake.in" @ONLY)
    file(
      GENERATE
      OUTPUT "${client_check}"
      INPUT "${generated_dir}/client.cmake.in")
    install(
      CODE [[
        foreach(component IN ITEMS exports licenses)
          if(NOT deepmd_preserve_${component})
            file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/${${component}_dir}"
                 TYPE FILE FILES ${${component}})
          endif()
        endforeach()
      ]]
      ${DEEPMD_SDK_COMPONENT})
  else()
    install(
      FILES "${version_file}" "${config_file}"
      DESTINATION "${cmake_files_install_dir}"
      ${DEEPMD_SDK_COMPONENT})
    install(
      EXPORT ${targets_export_name}
      NAMESPACE ${PROJECT_NAME}::
      DESTINATION "${cmake_files_install_dir}"
      ${DEEPMD_SDK_COMPONENT})
    install(
      FILES ${licenses}
      DESTINATION "${licenses_dir}"
      ${DEEPMD_SDK_COMPONENT})
    install(
      DIRECTORY "${DEEPMD_PUBLIC_HEADERS_DIR}"
      DESTINATION include
      ${DEEPMD_SDK_COMPONENT} FILES_MATCHING
      PATTERN "*.h"
      PATTERN "*.hpp")
    set(DEEPMD_RUNTIME_PREFIX "@CMAKE_INSTALL_PREFIX@")
    deepmd_install_config(
      "${DEEPMD_PUBLIC_HEADERS_DIR}/version.h.in" "${generated_dir}/version.h"
      include/deepmd ${DEEPMD_SDK_COMPONENT})
  endif()

  # Record only this project's SDK installation, before staging the C package.
  install(
    CODE [[
      list(SUBLIST CMAKE_INSTALL_MANIFEST_FILES ${deepmd_sdk_begin} -1 sdk_files)
      set(contents "")
      foreach(path IN LISTS sdk_files)
        deepmd_installed_path("${path}" output)
        string(APPEND contents "${output}\n")
      endforeach()
      if(sdk_files OR NOT EXISTS "${deepmd_manifest}")
        file(WRITE "${deepmd_manifest}" "${contents}")
      endif()
    ]]
    ${DEEPMD_SDK_COMPONENT})
  configure_file(cmake/cmake_uninstall.cmake.in cmake_uninstall.cmake @ONLY)
  add_custom_target(
    uninstall COMMAND "${CMAKE_COMMAND}" -P
                      "${PROJECT_BINARY_DIR}/cmake_uninstall.cmake")
endif()

if(PACKAGE_C)
  get_property(runtime_targets GLOBAL PROPERTY DEEPMD_RUNTIME_TARGETS)
  if(TARGET deepmd_runtime)
    # The archive must identify the linked LibTorch distribution even when the
    # packaging interpreter has a different installation.
    file(CONFIGURE OUTPUT "${generated_dir}/libtorch-root" CONTENT
         "@PyTorch_LIBRARY_PATH@/.." @ONLY)
  endif()
  set(PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES
      ""
      CACHE STRING
            "Additional runtime dependency names to exclude from the C package")
  set(PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES
      ""
      CACHE STRING
            "Additional runtime dependency paths to exclude from the C package")
  # LibTorch and the accelerator libraries are installed separately.
  set(external_runtime_names
      "lib(torch|c10|caffe2).*[.]so.*"
      "lib(shm|kineto|backend_with_compiler)[.]so.*"
      "lib(cuda|cublas|cufft|cufile|cupti|curand|cusolver|cusparse|nv|cudnn|nccl).*[.]so.*"
  )
  list(TRANSFORM external_runtime_names PREPEND ".*/" OUTPUT_VARIABLE
                                                      external_runtime_paths)
  set(package_root "${PROJECT_BINARY_DIR}/libdeepmd_c")
  set(packaged_targets
      "${generated_dir}/libdeepmd_c/${targets_export_name}.cmake")
  # The archive exports the same C target relative to its extraction directory.
  set(DEEPMD_INCLUDE_C_DIR "\${PACKAGE_PREFIX_DIR}/include")
  set(_deepmd_c_library
      "\${PACKAGE_PREFIX_DIR}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}${LIB_DEEPMD_C}${CMAKE_SHARED_LIBRARY_SUFFIX}"
  )
  configure_file(cmake/DeePMDImportedTargets.cmake.in "${packaged_targets}"
                 @ONLY)
  # Stage only this configuration's targets and their runtime closure.
  install(
    CODE "
    set(stage \"\$ENV{DESTDIR}${package_root}\")
    if(IS_SYMLINK \"\${stage}\" OR (EXISTS \"\${stage}\" AND NOT EXISTS \"\${stage}/.deepmd-package\"))
      message(FATAL_ERROR \"Refusing to replace an unrelated directory: \${stage}\")
    endif()
    file(REMOVE_RECURSE \"\${stage}\")
    file(MAKE_DIRECTORY \"\${stage}\")
    file(TOUCH \"\${stage}/.deepmd-package\")
    "
    COMPONENT package_c)
  list(TRANSFORM DEEPMD_C_HEADERS PREPEND "${DEEPMD_PUBLIC_HEADERS_DIR}/")
  install(
    FILES ${DEEPMD_C_HEADERS}
    DESTINATION "${package_root}/include/deepmd"
    COMPONENT package_c)
  install(
    FILES ${licenses}
    DESTINATION "${package_root}/share/licenses/DeePMD"
    COMPONENT package_c)
  install(
    TARGETS ${runtime_targets} RUNTIME_DEPENDENCY_SET package_deps
    DESTINATION "${package_root}/lib"
    COMPONENT package_c)
  install(
    RUNTIME_DEPENDENCY_SET
    package_deps
    PRE_EXCLUDE_REGEXES
    "libgcc_s[.]so.*"
    "libstdc[+][+][.]so.*"
    "lib(m|dl|rt|pthread|c|gomp)[.]so.*"
    "ld-.*[.]so.*"
    ${external_runtime_names}
    ${PACKAGE_C_RUNTIME_DEPENDENCY_PRE_EXCLUDE_REGEXES}
    POST_EXCLUDE_REGEXES
    ${external_runtime_paths}
    ${PACKAGE_C_RUNTIME_DEPENDENCY_POST_EXCLUDE_REGEXES}
    DESTINATION
    "${package_root}/lib"
    COMPONENT
    package_c)
  install(
    FILES "${version_file}" "${config_file}" "${packaged_targets}"
    DESTINATION "${package_root}/${cmake_files_install_dir}"
    COMPONENT package_c)
endif()
