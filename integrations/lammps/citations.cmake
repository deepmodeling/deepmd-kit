# Embed the same offline references in each LAMMPS distribution.
find_package(
  Python3 3.9
  COMPONENTS Interpreter
  REQUIRED)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
execute_process(
  COMMAND
    "${CMAKE_COMMAND}" -E env "PYTHONPATH=${root}/python"
    "${Python3_EXECUTABLE}" -B -S
    "${CMAKE_CURRENT_LIST_DIR}/generate_citations.py" "${output}"
    COMMAND_ERROR_IS_FATAL ANY)
