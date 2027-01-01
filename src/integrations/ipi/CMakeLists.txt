cmake_minimum_required(VERSION 3.25.2)
project(DeePMD_IPI LANGUAGES CXX)

find_package(DeePMD CONFIG REQUIRED)
set(third_party "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/third_party")
add_executable(dp_ipi driver.cpp socket.cpp)
target_compile_features(dp_ipi PRIVATE cxx_std_17)
target_include_directories(dp_ipi SYSTEM PRIVATE "${third_party}")
target_link_libraries(dp_ipi PRIVATE DeePMD::c)

# Keep the installed client usable beside the SDK or in a separate prefix.
if(APPLE)
  set(origin "@loader_path")
else()
  set(origin "$ORIGIN")
endif()
set_target_properties(
  dp_ipi
  PROPERTIES BUILD_WITH_INSTALL_RPATH ON
             INSTALL_RPATH "${origin}/../lib;$<TARGET_FILE_DIR:DeePMD::c>")

set(licenses
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../LICENSE"
    "${third_party}/json.LICENSE" "${CMAKE_CURRENT_SOURCE_DIR}/socket.LICENSE")
set(license_dir "share/licenses/dp_ipi")
# Check the entire destination before installing any files. A client must never
# replace another build's executable or take over SDK files.
string(
  CONFIGURE
    [[
  function(check_file source directory)
    get_filename_component(name "${source}" NAME)
    set(dest "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/${directory}/${name}")
    if(IS_SYMLINK "${dest}" OR IS_DIRECTORY "${dest}")
      message(FATAL_ERROR "Refusing to replace ${dest}")
    elseif(EXISTS "${dest}")
      execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
                      "${source}" "${dest}" RESULT_VARIABLE different)
      if(different)
        message(FATAL_ERROR "Refusing to replace ${dest}")
      endif()
    endif()
  endfunction()
  check_file("$<TARGET_FILE:dp_ipi>" bin)
  set(licenses "@licenses@")
  foreach(license IN LISTS licenses)
    check_file("${license}" "@license_dir@")
  endforeach()
]]
    check_install
  @ONLY)
install(CODE "${check_install}")
install(TARGETS dp_ipi RUNTIME DESTINATION bin)
install(FILES ${licenses} DESTINATION "${license_dir}")

option(BUILD_TESTING "Build i-PI protocol tests" OFF)
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory("../../../tests/integration/ipi" tests)
endif()
