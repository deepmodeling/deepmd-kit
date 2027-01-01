// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <deepmd/deepmd.hpp>
#include <string_view>

namespace LAMMPS_NS {

// Optional dense buffers are scratch space. Consumers always read the
// returned views, which may use SDK storage if a local buffer was too small.
struct OutputRequest {
  std::array<DP_OutputRequest, 6> fields{};
  size_t count = 0;

  void add(const char* name,
           const DP_Buffer* values = nullptr,
           const DP_Buffer* valid = nullptr) {
    fields[count++] = {name, values, valid};
  }

  bool has(std::string_view name) const {
    for (size_t i = 0; i < count; ++i) {
      if (name == fields[i].name) {
        return true;
      }
    }
    return false;
  }
};

// Conditions borrow host or device storage through submission. A view with
// rank zero denotes an absent input, even on a domain with zero atomic rows.
struct FrameInputs {
  DP_View positions{}, types{}, cell{};
  DP_View first_type{}, spin{}, frame{}, atomic{}, charge{};

  deepmd::Result evaluate(deepmd::Session& session,
                          const OutputRequest& request,
                          const DP_Neighbors& neighbors,
                          const DP_Partition* partition,
                          const DP_Stream* stream = nullptr) const;
};

}  // namespace LAMMPS_NS
