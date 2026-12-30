// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void error(const char* msg);

/* The Fortran-compatible interface uses TCP for inet > 0 and a Unix domain
   socket otherwise. The Unix address is /tmp/ipi_<host>. */
void open_socket_(int* psockfd, int* inet, int* port, const char* host);

/* Transfer exactly len bytes, retrying partial and interrupted operations.
   A negative length, premature EOF or unrecoverable error ends the client. */
void writebuffer_(int* psockfd, const char* data, int len);
void readbuffer_(int* psockfd, char* data, int len);

#ifdef __cplusplus
}
#endif
