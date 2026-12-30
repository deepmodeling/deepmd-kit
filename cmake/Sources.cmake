# The LAMMPS built-in package also uses this module from its own project.
get_filename_component(DEEPMD_REPOSITORY_ROOT "${CMAKE_CURRENT_LIST_DIR}"
                       DIRECTORY)
set(DEEPMD_CPP_SOURCE_DIR "${DEEPMD_REPOSITORY_ROOT}/src/cpp")
set(DEEPMD_PYTHON_SOURCE_DIR "${DEEPMD_REPOSITORY_ROOT}/src/python")
set(DEEPMD_INTEGRATIONS_SOURCE_DIR "${DEEPMD_REPOSITORY_ROOT}/src/integrations")
set(DEEPMD_PUBLIC_HEADERS_DIR "${DEEPMD_CPP_SOURCE_DIR}/include/deepmd")

# Only targets that invoke Python need an interpreter.
set(DEEPMD_PYTHON_VERSION "3.13")
