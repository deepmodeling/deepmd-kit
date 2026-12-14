// SPDX-License-Identifier: LGPL-3.0-or-later
#ifndef LMP_DEEPMD_MODIFY_LOOKUP_H
#define LMP_DEEPMD_MODIFY_LOOKUP_H

#include <string>

#include "fix.h"
#include "modify.h"

namespace LAMMPS_NS {

class Compute;

// The compute or the fix with the given ID, or nullptr if there is none.
// LAMMPS 7Jan2022 introduced the pointer lookups of Modify; later versions
// remove the index lookups and the public lists of fixes and computes.
inline Compute* deepmd_compute_by_id(Modify* modify, const std::string& id) {
#if LAMMPS_VERSION_NUMBER >= 20220107
  return modify->get_compute_by_id(id);
#else
  const int index = modify->find_compute(id);
  return index < 0 ? nullptr : modify->compute[index];
#endif
}

inline Fix* deepmd_fix_by_id(Modify* modify, const std::string& id) {
#if LAMMPS_VERSION_NUMBER >= 20220107
  return modify->get_fix_by_id(id);
#else
  const int index = modify->find_fix(id);
  return index < 0 ? nullptr : modify->fix[index];
#endif
}

// Whether any active fix has the exact given style name.
// LAMMPS 7Jan2022 introduced Modify::get_fix_by_style (which takes a regex
// pattern matched by utils::strmatch); later versions remove the public nfix
// and fix arrays (lammps/lammps commit 355cc8f40f92).
inline bool deepmd_has_fix_by_style(Modify* modify, const std::string& style) {
  if (modify == nullptr || style.empty()) {
    return false;
  }
#if LAMMPS_VERSION_NUMBER >= 20220107
  std::string pattern = "^";
  pattern.reserve(style.size() + 2);
  for (const char ch : style) {
    switch (ch) {
      case '\\':
      case '^':
      case '$':
      case '.':
      case '|':
      case '?':
      case '*':
      case '+':
      case '(':
      case ')':
      case '[':
      case ']':
      case '{':
      case '}':
        pattern.push_back('\\');
        break;
      default:
        break;
    }
    pattern.push_back(ch);
  }
  pattern.push_back('$');
  return !modify->get_fix_by_style(pattern).empty();
#else
  for (int ii = 0; ii < modify->nfix; ++ii) {
    if (modify->fix[ii] != nullptr && modify->fix[ii]->style != nullptr &&
        style == modify->fix[ii]->style) {
      return true;
    }
  }
  return false;
#endif
}

}  // namespace LAMMPS_NS

#endif
