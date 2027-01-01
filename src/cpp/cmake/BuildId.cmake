# SPDX-License-Identifier: LGPL-3.0-or-later

string(
  RANDOM
  LENGTH 40
  ALPHABET 0123456789abcdef id)
file(WRITE "${marker}" "DeePMD-ID=<${id}>")
if(rc)
  file(WRITE "${marker}.rc" "1 RCDATA \"${marker}\"\n")
  execute_process(COMMAND "${rc}" /nologo /fo "${marker}.res" "${marker}.rc"
                          COMMAND_ERROR_IS_FATAL ANY)
endif()
