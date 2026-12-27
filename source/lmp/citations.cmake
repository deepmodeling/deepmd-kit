# The plugin, built-in package and traditional LAMMPS target use the same
# embedded references. Generation needs only the host Python standard library.
function(deepmd_citation_header output)
  find_package(
    Python3 3.9
    COMPONENTS Interpreter
    REQUIRED)
  get_filename_component(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.."
                         ABSOLUTE)
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS "${root}/CITATIONS.bib"
               "${root}/deepmd/utils/bibliography.py"
               "${root}/source/lmp/generate_citations.py")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -B -S -m source.lmp.generate_citations
            "${output}" WORKING_DIRECTORY "${root}" COMMAND_ERROR_IS_FATAL ANY)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE AND DEFINED output)
  deepmd_citation_header("${output}")
endif()
