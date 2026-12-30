// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <stddef.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>

/* Callbacks follow POSIX read and write semantics. */
typedef ssize_t (*deepmd_socket_write_fn)(int, const void*, size_t);
typedef ssize_t (*deepmd_socket_read_fn)(int, void*, size_t);

/* Build /tmp/ipi_<host> without truncating or overflowing sun_path. */
int deepmd_build_unix_socket_address(struct sockaddr_un* address,
                                     const char* host);

/* Send exactly len bytes. A write without progress fails with EPIPE. */
int deepmd_write_all(int sockfd,
                     const char* data,
                     size_t len,
                     deepmd_socket_write_fn write_fn);

/* Receive exactly len bytes. Premature EOF fails with ECONNRESET. */
int deepmd_read_all(int sockfd,
                    char* data,
                    size_t len,
                    deepmd_socket_read_fn read_fn);
