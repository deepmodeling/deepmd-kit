// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <cstdint>
#include <vector>

#include "workspace/local_node_extent.h"

namespace deepmd {

// A frozen model owns one selection for the lifetime of a host mapping
// and its constants. The owner retires captured graphs before clearing
// Species::tables on a mapping or generation change.
class SpeciesTables final : public LocalNodeExtent::Species::Tables {
 public:
  enum class Rows { Real, Padded, OrderedPair };

  // A missing or mutable mapping returns nullptr. The last model index
  // is padding and is excluded from real_types.
  static SpeciesTables* bind(const at::Tensor& counts, std::int64_t real_types);

  std::int64_t size() const { return size_; }

  // Maps model indices to compact indices. Padding and unmapped entries
  // map to size(). An undefined tensor denotes an identity mapping.
  const at::Tensor& remap() const { return remap_; }

  // Select the leading axis of an immutable table. Ordered pairs include
  // padding on both axes and flatten with the second index varying fastest.
  // Prepare each distinct table on the evaluation stream before capture.
  // A flat record can start with several matrices of the same row count.
  // Their column widths determine the offsets. The suffix is independent
  // of the species selection and follows the compacted matrices unchanged.
  at::Tensor select(const at::Tensor& table,
                    Rows rows,
                    at::IntArrayRef widths = {});

 private:
  SpeciesTables(const std::vector<std::int64_t>& types,
                std::int64_t real_types,
                at::Device device);

  struct Entry {
    at::Tensor source, selected;
    Rows rows;
    std::vector<std::int64_t> widths;
  };

  std::int64_t size_, real_types_;
  at::Device device_;
  at::Tensor remap_, padded_, real_, pairs_;
  std::vector<Entry> tables_;
};

}  // namespace deepmd
