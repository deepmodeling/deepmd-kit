// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/* The Fortran interface connects to host on *port over TCP for *inet > 0
   or to the Unix domain socket /tmp/ipi_<host> otherwise. On success,
   *psockfd receives the connected descriptor. Errors terminate the client. */
void open_socket_(int* psockfd, int* inet, int* port, const char* host);

/* Transfer exactly len bytes, retrying partial and interrupted operations.
   A negative length, premature EOF or unrecoverable error ends the client. */
void writebuffer_(int* psockfd, const char* data, int len);
void readbuffer_(int* psockfd, char* data, int len);

#ifdef __cplusplus
}
#endif
