// SPDX-License-Identifier: LGPL-3.0-or-later
/* A minimal wrapper for socket communication.

Copyright (C) 2013, Joshua More and Michele Ceriotti

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/

#include "sockets.h"

#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include "sockets_internal.h"

static const char unix_prefix[] = "/tmp/ipi_";

int deepmd_build_unix_socket_address(struct sockaddr_un* address,
                                     const char* host) {
  if (address == NULL || host == NULL) {
    errno = EINVAL;
    return -1;
  }

  const size_t host_length = strlen(host);
  // sizeof(unix_prefix) reserves the terminator for the complete path.
  if (host_length > sizeof(address->sun_path) - sizeof(unix_prefix)) {
    errno = ENAMETOOLONG;
    return -1;
  }

  memset(address, 0, sizeof(*address));
  address->sun_family = AF_UNIX;
  memcpy(address->sun_path, unix_prefix, sizeof(unix_prefix) - 1);
  memcpy(address->sun_path + sizeof(unix_prefix) - 1, host, host_length + 1);
  return 0;
}

int deepmd_write_all(int sockfd,
                     const char* data,
                     size_t len,
                     deepmd_socket_write_fn write_fn) {
  size_t written = 0;

  if (write_fn == NULL || (data == NULL && len != 0)) {
    errno = EINVAL;
    return -1;
  }

  while (written < len) {
    ssize_t count = write_fn(sockfd, data + written, len - written);
    if (count > 0) {
      written += (size_t)count;
    } else if (count == 0) {
      errno = EPIPE;
      return -1;
    } else if (errno != EINTR) {
      return -1;
    }
  }
  return 0;
}

int deepmd_read_all(int sockfd,
                    char* data,
                    size_t len,
                    deepmd_socket_read_fn read_fn) {
  size_t received = 0;

  if (read_fn == NULL || (data == NULL && len != 0)) {
    errno = EINVAL;
    return -1;
  }

  while (received < len) {
    ssize_t count = read_fn(sockfd, data + received, len - received);
    if (count > 0) {
      received += (size_t)count;
    } else if (count == 0) {
      errno = ECONNRESET;
      return -1;
    } else if (errno != EINTR) {
      return -1;
    }
  }
  return 0;
}

static void socket_error(const char* message) {
  perror(message);
  exit(-1);
}

void open_socket_(int* psockfd, int* inet, int* port, const char* host) {
  if (host == NULL) {
    errno = EINVAL;
    socket_error("Missing socket host");
  }

  const int family = *inet > 0 ? AF_INET : AF_UNIX;
  struct sockaddr_in tcp = {0};
  struct sockaddr_un local;
  const struct sockaddr* address;
  socklen_t length;
  if (family == AF_INET) {
    const struct hostent* server = gethostbyname(host);
    if (server == NULL) {
      fprintf(stderr, "Cannot resolve host %s for port %d\n", host, *port);
      exit(-1);
    }
    tcp.sin_family = family;
    tcp.sin_port = htons(*port);
    memcpy(&tcp.sin_addr, server->h_addr_list[0], sizeof(tcp.sin_addr));
    address = (const struct sockaddr*)&tcp;
    length = sizeof(tcp);
  } else {
    if (deepmd_build_unix_socket_address(&local, host) < 0) {
      fprintf(stderr, "Invalid Unix socket path %s%s: %s\n", unix_prefix, host,
              strerror(errno));
      exit(-1);
    }
    address = (const struct sockaddr*)&local;
    length = sizeof(local);
  }

  const int sockfd = socket(family, SOCK_STREAM, 0);
  if (sockfd < 0 || connect(sockfd, address, length) < 0) {
    const char* operation = sockfd < 0 ? "opening" : "connecting to";
    if (family == AF_INET) {
      fprintf(stderr, "Error %s socket %s:%d: %s\n", operation, host, *port,
              strerror(errno));
    } else {
      fprintf(stderr, "Error %s socket %s: %s\n", operation, local.sun_path,
              strerror(errno));
    }
    exit(-1);
  }
  *psockfd = sockfd;
}

void writebuffer_(int* psockfd, const char* data, int len) {
  if (len < 0) {
    errno = EINVAL;
    socket_error("Error writing to socket: invalid buffer length");
  }
  if (deepmd_write_all(*psockfd, data, (size_t)len, write) < 0) {
    socket_error("Error writing to socket");
  }
}

void readbuffer_(int* psockfd, char* data, int len) {
  if (len < 0) {
    errno = EINVAL;
    socket_error("Error reading from socket: invalid buffer length");
  }
  if (deepmd_read_all(*psockfd, data, (size_t)len, read) < 0) {
    socket_error("Error reading from socket");
  }
}
