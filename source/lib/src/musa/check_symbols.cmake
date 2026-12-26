# SPDX-License-Identifier: LGPL-3.0-or-later

# A host-only stub can compile successfully without emitting device code.
execute_process(COMMAND "${READELF}" -Ws test_musa.elf
                OUTPUT_VARIABLE symbols COMMAND_ERROR_IS_FATAL ANY)
foreach(kernel test_wmma test_sqmma test_warp test_counts)
  if(NOT symbols MATCHES
     " +[1-9][0-9]* +FUNC +GLOBAL +(PROTECTED|DEFAULT) +[0-9]+ +${kernel}\n")
    message(FATAL_ERROR "Missing mp_31 kernel ${kernel}")
  endif()
endforeach()
