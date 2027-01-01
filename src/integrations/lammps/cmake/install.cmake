# SPDX-License-Identifier: LGPL-3.0-or-later

if(APPLE)
  target_link_options(deepmd_lmp PRIVATE "LINKER:-undefined,dynamic_lookup")
  set(origin "@loader_path")
else()
  set(origin "$ORIGIN")
endif()
set_target_properties(
  deepmd_lmp
  PROPERTIES BUILD_WITH_INSTALL_RPATH ON
             INSTALL_RPATH
             "${origin};${origin}/..;$<TARGET_FILE_DIR:DeePMD::c>")
install(TARGETS deepmd_lmp DESTINATION lib)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp")
set(autoload "${CMAKE_CURRENT_BINARY_DIR}/deepmd_lmp/dpplugin.so")
file(CREATE_LINK
     "../${CMAKE_SHARED_MODULE_PREFIX}deepmd_lmp${CMAKE_SHARED_MODULE_SUFFIX}"
     "${autoload}" SYMBOLIC)
install(FILES "${autoload}" DESTINATION lib/deepmd_lmp)
