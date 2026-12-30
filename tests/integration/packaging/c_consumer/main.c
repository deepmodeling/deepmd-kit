// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/c_api.h>
#include <stddef.h>

int main(void) {
  DP_Nlist* list = DP_NewNlist(0, NULL, NULL, NULL);
  const char* error = DP_NlistCheckOK(list);
  const int failed = error[0] != '\0';
  DP_DeleteChar(error);
  DP_DeleteNlist(list);
  return failed;
}
