# SPDX-License-Identifier: LGPL-3.0-or-later

# The bibliography parser is a standalone, standard-library-only build input.
set(citation_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../python/deepmd/files")
set(bibliography "${CMAKE_CURRENT_SOURCE_DIR}/../../../CITATIONS.bib")
set(header "${CMAKE_CURRENT_BINARY_DIR}/deepmd_citations.h")
add_custom_command(
  OUTPUT "${header}"
  COMMAND
    "${CMAKE_COMMAND}" -E env "PYTHONPATH=${citation_dir}"
    "${Python_EXECUTABLE}" -B -S
    "${CMAKE_CURRENT_SOURCE_DIR}/citations/generate.py" "${bibliography}"
    "${header}"
  DEPENDS citations/generate.py "${citation_dir}/citation.py" "${bibliography}"
  VERBATIM)
