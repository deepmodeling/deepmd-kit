// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/record_function.h>
#include <c10/util/ScopeExit.h>

namespace deepmd_test {

/// Observe inputs on this thread until the returned guard goes out of scope.
[[nodiscard]] inline auto observe_inputs(
    at::RecordScope scope, at::RecordFunctionCallback::StartCallback start) {
  const auto handle = at::addThreadLocalCallback(
      at::RecordFunctionCallback(start).needsInputs(true).scopes({scope}));
  return c10::make_scope_exit([handle]() { at::removeCallback(handle); });
}

}  // namespace deepmd_test
