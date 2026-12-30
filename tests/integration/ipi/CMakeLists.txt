# Deterministic partial reads and writes require control of each socket call.
add_executable(test_ipi_sockets test_sockets.c)
deepmd_target_defaults(test_ipi_sockets)
target_link_libraries(test_ipi_sockets PRIVATE ${LIB_DEEPMD_IPI})
add_test(NAME test_ipi_sockets COMMAND test_ipi_sockets)
