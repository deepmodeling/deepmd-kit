// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "direct_workspace.h"

struct CUgraph_st;
struct CUevent_st;

namespace deepmd {

// A binding supplies host metadata for an argument during a single
// synchronous submission. Only an exact pointer match can use that value.
// The library owns the thread-local scope across producer and backend DSOs.
template <class Value>
class CanonicalBinding {
 public:
  CanonicalBinding(const void* key, Value value);
  ~CanonicalBinding();
  CanonicalBinding(const CanonicalBinding&) = delete;
  CanonicalBinding& operator=(const CanonicalBinding&) = delete;

  static Value lookup(const void* key);

 private:
  const void* key_;
  Value value_;
  const CanonicalBinding* previous_;
  static thread_local const CanonicalBinding* current_;
};

// A zero limit denotes an arbitrary CSR. A producer with a proven
// maximum degree associates it with the destination row pointer.
using CanonicalRowBound = CanonicalBinding<std::int64_t>;

// A producer binds the immutable plan generation to the address of its
// DP_HaloExchange when every captured buffer, extent and callback argument
// stays fixed until a collective transition. Zero requests per-step checks.
// Leaving a fixed layout requires a transition on all participating ranks.
using CanonicalHaloEpoch = CanonicalBinding<std::uint64_t>;

// All participants bind the same decision to the DP_HaloExchange. When
// enabled, the step consumes only the owned prefix of the folded forces.
using CanonicalForceFold = CanonicalBinding<bool>;

// The positive number of owned entries in a DP_HaloExchange demand mask
// whose -1 entries certify receivers with only owned candidate sources.
using CanonicalInterior = CanonicalBinding<std::int32_t>;

// A transient batch can report its peak workspace fraction to the caller.
// Zero means no estimate. A full budget discourages further batch growth.
using CanonicalWorkspaceFraction = CanonicalBinding<double*>;

// A compact producer consumes forces in the engine's physical order. The
// optional thermo output is E, xx, yy, zz, xy, xz, yz in the engine's units.
struct DirectBuffers {
  double *forces, *energies, *virial;
  const int* active;
  int* expired;
  double scale;
  const int* local = nullptr;
  // A rejected neighbor fill must not add its partial forces to the caller.
  const std::size_t* overflow = nullptr;
  double* thermo = nullptr;
  double energy_scale = 1.0;
};

struct DirectWriteback {
  DirectBuffers buffers{};
  void (*prepare)(void*, void*, const dpa4c::DirectWorkspace&) = nullptr;
  bool force_only = false;
  bool force_only_launched = false;
  bool written = false;
  dpa4c::DirectWorkspace workspace{};
};

// Borrowed until the next evaluation. Serialize submissions with the model.
// Each external launch must wait for completion and re-record it on the
// launch stream. The model owns this event even after that stream retires.
struct DirectGraphView {
  CUgraph_st* full = nullptr;
  CUgraph_st* force_only = nullptr;
  std::uint64_t generation = 0;
  CUevent_st* completion = nullptr;
};

// Keep bindings with resident graph outputs distinct across shared libraries.
// Keep the event-bearing view distinct from earlier graph bindings across DSOs.
struct EventResidentEdges {
  using Binding = CanonicalBinding<EventResidentEdges*>;
  const void* source;
  // Physical image rows [qx, qy, qz, model row], in length_scale units.
  const std::int32_t* packed_images;
  const std::int64_t* row_ptr;
  std::int64_t storage;
  float length_scale;
  double cutoff2;
  bool reciprocal;
  DirectWriteback* writeback = nullptr;
  DirectGraphView* graphs = nullptr;
  bool used = false;
  struct Parameters;
  std::shared_ptr<Parameters>* parameters = nullptr;
};

using DirectEdges = EventResidentEdges;

// A nine-column endpoint tally, distinct from the centroid virial.
struct PairVirial {
  using Binding = CanonicalBinding<PairVirial*>;
  double* output;
  bool written = false;
};

// One collective vote covers an attempted evaluation. Eager paths can
// validate before exchanging rows. A graph replay leaves the vote to its
// producer, which commits the buffered outputs only after all ranks agree.
class CanonicalRetry {
 public:
  using Binding = CanonicalBinding<CanonicalRetry*>;
  using Vote = bool (*)(void*, bool);

  CanonicalRetry(void* context, Vote vote) : context_(context), vote_(vote) {}

  bool overflow(bool stream_complete = false) {
    if (state_ == Pending) {
      state_ = vote_(context_, stream_complete) ? Rejected : Accepted;
    }
    return state_ == Rejected;
  }

  // The repeated submission uses a proven upper bound on every rank.
  void repeat() { state_ = Repeated; }
  bool repeated() const { return state_ == Repeated; }

 private:
  enum State { Pending, Accepted, Rejected, Repeated };
  void* context_;
  Vote vote_;
  State state_ = Pending;
};

}  // namespace deepmd
