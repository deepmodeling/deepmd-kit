// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <c10/util/tempfile.h>
#include <caffe2/serialize/inline_container.h>

#include <string>

namespace deepmd_test {

// Both readers consume the same compressed PT2 metadata record.
inline c10::TempFile canonical_metadata_archive() {
  const std::string record = R"({
    "lower_input_kind": "dpa_canonical",
    "graph_main_halo": true,
    "canonical_requires_source_csr": true,
    "canonical_has_long_range": false,
    "graph_replicated_domain": true,
    "graph_reads_n_global": true,
    "graph_neutral_requires_n_global": true,
    "canonical_slab": {"hops": 3, "node_bytes": 14400, "fixed_bytes": 1179648}
  })";
  auto archive = c10::make_tempfile("deepmd-pt2-");
  {
    caffe2::serialize::PyTorchStreamWriter writer(archive.name);
    writer.writeRecord("extra/metadata.json", record.data(), record.size(),
                       true);
  }
  return archive;
}

}  // namespace deepmd_test
