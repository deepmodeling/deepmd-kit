// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "canonical_graph.h"
#include "errors.h"
#include "execution/halo.h"
#include "graph/tensors.h"
#include "local_node_extent.h"
#include "program_layout.h"
#include "session/aoti.h"

namespace deepmd::runtime {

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
    const std::int64_t* destination_row_ptr;
    const std::int64_t* source_row_ptr;
    const std::int64_t* source_order;
    std::int64_t local, total, edge_storage;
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
};

// Resolve all bindings and per-submission targets once per canonical call.
// Only an explicitly empty, noncollective exchange identifies a replica.
// A collective rank with no swaps still participates in the plan.
struct CanonicalSubmission {
  using Mesh = std::array<std::int64_t, 3>;

  const CanonicalRequest& call;
  const torch::Device device;
  const DP_CanonicalStep* const step;
  const bool long_range, empty_domain, replicated, domain, fold_force;
  const std::uint64_t epoch;
  CanonicalRetry* const retry;

  // Resolved during local preparation inside the domain vote.
  bool retained = false, allow_replay = false;
  std::int64_t rows = 0;
  // Write destinations: callbacks omit force pointers; domains stage energy.
  CanonicalRequest::Outputs targets;
  Program* selected = nullptr;
  Mesh mesh{};
  at::Tensor cell;
  const HaloTensors* exchange = nullptr;

  CanonicalSubmission(const CanonicalRequest& call,
                      const ProgramMetadata& program,
                      torch::Device device)
      : call(call),
        device(device),
        step(resolve_step(call.context.request, program.spin_scheme)),
        long_range(program.spin_scheme == SpinScheme::None &&
                   program.long_range),
        empty_domain(long_range && call.context.world && !call.graph.total),
        replicated(program.spin_scheme == SpinScheme::None &&
                   program.replicated_domain && step && !call.context.world &&
                   call.graph.local > 0 && empty_exchange(call.context.halo)),
        domain(!call.context.halo && !long_range &&
               call.graph.local < call.graph.total),
        fold_force(call.context.halo &&
                   CanonicalForceFold::lookup(call.context.halo)),
        epoch(call.context.halo ? CanonicalHaloEpoch::lookup(call.context.halo)
                                : 0),
        retry(call.context.halo
                  ? CanonicalRetry::Binding::lookup(call.context.halo)
                  : nullptr),
        allow_replay(!replicated),
        targets{nullptr, step ? nullptr : call.outputs.force,
                call.outputs.virial, call.outputs.atom_virial,
                step ? nullptr : call.outputs.magnetic} {}

  bool collective() const {
    return long_range || (call.context.halo && call.context.halo->collective);
  }
  bool rejected(bool stream_complete = false) const {
    return retry && retry->overflow(stream_complete);
  }

  void check(const ProgramMetadata& program) const {
    const auto* halo = call.context.halo;
    const auto& graph = call.graph;
    if (fold_force && (!step || call.outputs.atom_virial || !halo->collective ||
                       !halo->plan_generation)) {
      throw deepmd_exception(
          "Force folding requires a collective device step without "
          "an atomic virial.");
    }
    if (!empty_domain || graph.local || graph.edge_storage) {
      validate(program);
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

  void validate(const ProgramMetadata& program) const {
    const auto& graph = call.graph;
    const auto& out = call.outputs;
    if (graph.local < 0 || graph.total <= 0 || graph.local > graph.total ||
        graph.edge_storage < kMinCanonicalEdges) {
      throw deepmd_exception(
          "Received nloc=" + std::to_string(graph.local) +
          ", nall_nodes=" + std::to_string(graph.total) +
          ", edge_storage=" + std::to_string(graph.edge_storage) +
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
    require(graph.destination_row_ptr, "d_destination_row_ptr");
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
    if ((!graph.source_row_ptr || !graph.source_order) &&
        (graph.source_row_ptr || graph.source_order || out.atom_virial ||
         program.source_csr)) {
      throw deepmd_exception(
          "Provide both d_source_row_ptr and d_source_order. Omit both only "
          "when the model accepts an absent source view and the call omits "
          "the per-atom virial.");
    }
  }
};

}  // namespace deepmd::runtime
