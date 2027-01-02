cmake_minimum_required(VERSION 3.25.2)
include(cmake/Version.cmake)
project(
  DeePMD
  VERSION "${version}"
  LANGUAGES CXX)

include(cmake/Configure.cmake)
add_subdirectory(src/cpp)
include(cmake/Install.cmake)

option(BUILD_TESTING "Build native tests from the source checkout" OFF)
if(BUILD_TESTING)
  enable_language(C)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
