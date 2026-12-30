cmake_minimum_required(VERSION 3.19...3.25.2)

# Embed the same offline references in each LAMMPS distribution.
if(NOT Python_EXECUTABLE
   AND NOT Python_ROOT
   AND NOT Python_ROOT_DIR
   AND Python3_EXECUTABLE)
  find_package(
    Python3 ${python_version}
    COMPONENTS Interpreter
    QUIET)
  if(Python3_Interpreter_FOUND)
    set(python_executable "${Python3_EXECUTABLE}")
  endif()
endif()
if(NOT python_executable)
  find_package(
    Python ${python_version}
    COMPONENTS Interpreter
    REQUIRED)
  set(python_executable "${Python_EXECUTABLE}")
endif()
execute_process(
  COMMAND
    "${CMAKE_COMMAND}" -E env "PYTHONPATH=${python_source}"
    "${python_executable}" -B -S
    "${CMAKE_CURRENT_LIST_DIR}/generate_citations.py" "${output}"
    COMMAND_ERROR_IS_FATAL ANY)
