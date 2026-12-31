// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

#include "canonical_graph.h"
#include "errors.h"
#include "execution/halo.h"
#include "graph/tensors.h"
#include "graph_replay.h"
#include "local_node_extent.h"
#include "session/layout.h"

namespace deepmd::runtime {

struct EnergySession;

/** Validate source width before wrapping caller buffers or replaying a graph.
 */
inline void check_canonical_index(const void* source,
                                  DP_CanonicalIndexWidth width,
                                  std::int64_t node_count) {
  if (width != DP_CANONICAL_INDEX32 && width != DP_CANONICAL_INDEX64) {
    throw deepmd_exception("canonical index width must be four or eight bytes");
  }
  if (width == DP_CANONICAL_INDEX32 &&
      canonical_index_width(node_count) != width) {
    throw deepmd_exception("canonical node count requires 64-bit indices");
  }
  if (reinterpret_cast<std::uintptr_t>(source) % width != 0) {
    throw deepmd_exception(
        "canonical source must be aligned to its word width");
  }
}

// All pointers belong to the caller. A device step consumes the force
// tensors while the runtime still owns them, in place of pointer outputs.
struct CanonicalRequest {
  struct Graph {
    const std::int64_t* atype;
    const void* source;
    DP_CanonicalIndexWidth width;
    const float* edge_vec;
    const std::int64_t* destination_rows;
    const std::int64_t* source_rows;
    const std::int64_t* source_order;
    std::int64_t local, total, edges;
    const float* spin = nullptr;
  } graph;

  struct Outputs {
    double* atom_energy;
    double* force;
    double* virial;
    double* atom_virial;
    double* magnetic = nullptr;

    LocalNodeExtent::Tally tally() const {
      using Tally = LocalNodeExtent::Tally;
      return atom_virial ? Tally::Atomic : virial ? Tally::Global : Tally::None;
    }
  } outputs;

  struct Context {
    void* world;
    const DP_HaloExchange* halo;
    void* stream;
    const DP_CanonicalStep* request;
  } context;

  const double* coord = nullptr;
  const double* box = nullptr;

  // Null source keys identify the workspace's immutable placeholders.
  // The callback layout describes captured addresses and scalar arguments.
  // The host context itself is only used when enqueuing the callbacks.
  GraphReplay::Key replay_inputs(const DP_CanonicalStep* step,
                                 bool long_range) const {
    GraphReplay::Key key;
    // Reserve room for the workspace and exchange identities as well.
    key.reserve(36 + static_cast<std::size_t>(step ? step->layout_size : 0));
    key.insert(
        key.end(),
        {address_key(graph.atype), address_key(graph.source),
         address_key(graph.edge_vec), address_key(graph.destination_rows),
         address_key(graph.source_rows), address_key(graph.source_order),
         address_key(graph.spin), address_key(long_range ? coord : nullptr),
         address_key(step ? nullptr : outputs.force),
         address_key(step ? nullptr : outputs.magnetic),
         address_key(outputs.virial), address_key(outputs.atom_virial),
         address_key(context.stream), graph.width,
         step ? step->layout_size : 0});
    if (step) {
      key.push_back(reinterpret_cast<std::intptr_t>(step->bind_stream));
      key.push_back(reinterpret_cast<std::intptr_t>(step->fill));
      key.push_back(reinterpret_cast<std::intptr_t>(step->consume));
      key.insert(key.end(), step->layout, step->layout + step->layout_size);
    }
    return key;
  }

  void submit(EnergySession& model) const;
};

// Resolve all bindings of the physical exchange once per submission.
// Only an explicitly empty, noncollective exchange identifies a replica.
// A collective rank with no swaps still participates in the plan.
struct CanonicalSubmission {
  const DP_CanonicalStep* const step;
  const bool long_range;
  const bool empty_domain;
  const bool replicated;
  const bool fold_force;
  const std::uint64_t epoch;
  CanonicalRetry* const retry;

  CanonicalSubmission(const CanonicalRequest& call,
                      const ProgramMetadata& program)
      : step(resolve_step(call.context.request, program.spin_scheme)),
        long_range(program.spin_scheme == SpinScheme::None &&
                   program.long_range),
        empty_domain(long_range && call.context.world && !call.graph.total),
        replicated(program.spin_scheme == SpinScheme::None &&
                   program.replicated_domain && step && !call.context.world &&
                   call.graph.local > 0 && empty_exchange(call.context.halo)),
        fold_force(call.context.halo &&
                   CanonicalForceFold::lookup(call.context.halo)),
        epoch(call.context.halo ? CanonicalHaloEpoch::lookup(call.context.halo)
                                : 0),
        retry(call.context.halo
                  ? CanonicalRetry::Binding::lookup(call.context.halo)
                  : nullptr) {}

  void check(const CanonicalRequest& call,
             const ProgramMetadata& program) const {
    const auto* halo = call.context.halo;
    const auto& graph = call.graph;
    if (fold_force && (!step || call.outputs.atom_virial || !halo->collective ||
                       !halo->plan_generation)) {
      throw deepmd_exception(
          "Force folding requires a collective device step without "
          "an atomic virial.");
    }
    if (!empty_domain || graph.local || graph.edges) {
      validate(call, program);
    }
    check_canonical_halo(halo, program.main_halo, graph.local, graph.total,
                         fold_force);
  }

 private:
  static const DP_CanonicalStep* resolve_step(const DP_CanonicalStep* request,
                                              SpinScheme scheme) {
    // A native-spin request with species metadata alone uses direct outputs.
    if (scheme == SpinScheme::Native && request && !request->consume &&
        !request->fill && !request->bind_stream) {
      return nullptr;
    }
    return request;
  }

  static bool empty_exchange(const DP_HaloExchange* halo) {
    return halo && !halo->nswap && !halo->collective &&
           !halo->plan_generation && !halo->d_sendlist && !halo->d_required;
  }

  void validate(const CanonicalRequest& call,
                const ProgramMetadata& program) const {
    const auto& graph = call.graph;
    const auto& out = call.outputs;
    if (graph.local < 0 || graph.total <= 0 || graph.local > graph.total ||
        graph.edges < kMinCanonicalEdges) {
      throw deepmd_exception(
          "Received nloc=" + std::to_string(graph.local) +
          ", nall_nodes=" + std::to_string(graph.total) +
          ", edge_storage=" + std::to_string(graph.edges) +
          ". Expected 0 <= nloc <= nall_nodes, nall_nodes > 0 and "
          "edge_storage >= " +
          std::to_string(kMinCanonicalEdges) + ".");
    }
    check_canonical_index(graph.source, graph.width, graph.total);
    if (step && (!step->bind_stream || !step->consume || !call.context.stream ||
                 !step->layout || step->layout_size <= 0)) {
      throw deepmd_exception(
          "A canonical engine step requires stream, bind_stream, consume "
          "and a nonempty layout.");
    }
    const auto require = [](const void* pointer, const char* name) {
      if (!pointer) {
        throw deepmd_exception(
            std::string("compute_canonical_graph_gpu requires ") + name + ".");
      }
    };
    require(graph.atype, "d_atype");
    require(graph.source, "d_source");
    require(graph.edge_vec, "d_edge_vec");
    require(graph.destination_rows, "d_destination_row_ptr");
    if (program.spin_scheme == SpinScheme::Native) {
      require(graph.spin, "d_spin");
      if (!step) {
        require(out.magnetic, "d_force_mag");
      }
    }
    if (!step) {
      require(out.force, "d_force");
      if (graph.local) {
        require(out.atom_energy, "d_atom_energy");
      }
    }
    if ((!graph.source_rows || !graph.source_order) &&
        (graph.source_rows || graph.source_order || out.atom_virial ||
         program.source_csr)) {
      throw deepmd_exception(
          "Provide both d_source_row_ptr and d_source_order. Omit both only "
          "when the model accepts an absent source view and the call omits "
          "the per-atom virial.");
    }
  }
};

}  // namespace deepmd::runtime
