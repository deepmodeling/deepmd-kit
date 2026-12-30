// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "session/archive.h"

namespace deepmd_test {

inline deepmd::runtime::JsonValue bounded_program_metadata() {
  return deepmd::runtime::JsonValue::parse(R"({
    "program_layout": {"device": "cpu"}, "type_map": ["O", "H"],
    "lower_input_kind": "graph", "bounded_neighbors": true, "is_spin": false,
    "ntypes": 2, "rcut": 6.0, "dim_chg_spin": 0, "do_atomic_virial": false,
    "has_message_passing": true, "has_comm_artifact": false,
    "graph_main_halo": false, "graph_source_csr": false,
    "graph_reads_owner": true, "graph_selection_limit": 4,
    "graph_edge_dtype": "float32", "graph_coord_dtype": "float64",
    "graph_reads_displacements": true, "graph_reads_sources": false,
    "graph_reads_coord": false
  })");
}

}  // namespace deepmd_test
