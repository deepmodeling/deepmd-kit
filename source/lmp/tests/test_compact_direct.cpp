// SPDX-License-Identifier: LGPL-3.0-or-later
// Pass the two-species energy and multiblock fixtures from gen_dpa4c_canonical.
#include <Kokkos_Core.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "DeepPot.h"
#include "compact_direct_graph_kokkos.h"

namespace {
using namespace LAMMPS_NS;
using Space = Kokkos::Cuda;
template <class T>
using Array = Kokkos::View<T*, Space>;

void require(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

template <class T>
Array<T> upload(std::initializer_list<T> data) {
  Array<T> array("input", data.size());
  auto host = Kokkos::create_mirror_view(array);
  std::copy(data.begin(), data.end(), host.data());
  Kokkos::deep_copy(array, host);
  return array;
}

struct Producer {
  CompactDirectRows<Space> rows;
  int calls = 0;

  static void prepare(void* context,
                      void* stream,
                      const deepmd::dpa4c::DirectWorkspace& work) {
    auto& self = *static_cast<Producer*>(context);
    ++self.calls;
    self.rows.input.update_direct(stream, work);
  }
};

void check_refresh() {
  // Only the ghost moves. Reusing a list requires a strict half-skin bound.
  const auto x = upload<double>({0., 0., 0., 1., 0., 0.});
  const auto reference = upload<double>({0., 0., 0., 1., 0., 0.});
  const auto type = upload<int>({1});
  const auto map = upload<int>({0});
  Array<int4> packed("images", 2);
  Array<std::int64_t> model_type("types", 1);
  Array<unsigned long long> ticket("ticket", 1), status("status", 1);
  Kokkos::View<deepmd::dpa4c::EvaluationWords, Space> words("words");
  Kokkos::View<CompactDirectRefresh, Space> refresh("refresh");
  CompactDirectInput in{};
  in.x = x.data();
  in.xs0 = 3;
  in.xs1 = 1;
  in.type = type.data();
  in.type_map = map.data();
  in.nlocal = in.rows = 1;
  in.capacity = 2;
  in.refresh = refresh.data();
  in.nall = &in.refresh->active;
  in.limit2 = 0.25;
  in.reference = reference.data();
  in.period = 10;
  in.ticket = ticket.data();
  in.status = status.data();
  in.model_type = model_type.data();
  in.packed = packed.data();
  in.position_scale = 0x1p24;
  CompactDirectRefresh state{};
  state.active = 2;
  const auto update = [&](int expected) {
    Kokkos::deep_copy(refresh, state);
    compact_direct_displacement<true><<<1, 32>>>(in, words.data());
    require(cudaDeviceSynchronize() == cudaSuccess, "displacement check");
    Kokkos::deep_copy(state, refresh);
    require(state.expired == expected, "unexpected inner filter trigger");
    state.expired = 0;
  };
  update(CompactDirectRefresh::scheduled);
  const int left = state.remaining;
  state.overflow = 6;
  state.expired = CompactDirectRefresh::invalid;
  update(CompactDirectRefresh::invalid);
  require(!state.overflow && state.remaining == left, "retry shifted cadence");
  Kokkos::deep_copy(Kokkos::subview(x, 3), std::nextafter(1.5, 1.));
  update(0);
  Kokkos::deep_copy(Kokkos::subview(x, 3), 1.5);
  update(CompactDirectRefresh::moved);
  Kokkos::deep_copy(Kokkos::subview(reference, 3), 1.5);
  Kokkos::deep_copy(Kokkos::subview(x, 3), std::nextafter(2., 3.));
  update(CompactDirectRefresh::moved);
  Kokkos::deep_copy(reference, x);
  for (int i = 4; i < in.period; ++i) {
    update(0);
  }
  update(CompactDirectRefresh::scheduled);
}

void replay_child(const deepmd::DirectGraphView& view, bool only, bool wait) {
  auto check_cuda = [](cudaError_t rc) {
    if (rc != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(rc));
    }
  };
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphNode_t child;
  cudaGraphExec_t exec;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check_cuda(cudaGraphCreate(&graph, 0));
  check_cuda(cudaGraphAddChildGraphNode(&child, graph, nullptr, 0,
                                        only ? view.force_only : view.full));
  check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  check_cuda(cudaStreamWaitEvent(stream, view.completion, 0));
  check_cuda(cudaGraphLaunch(exec, stream));
  check_cuda(cudaEventRecord(view.completion, stream));
  check_cuda(cudaStreamDestroy(stream));
  check_cuda(cudaGraphExecDestroy(exec));
  check_cuda(cudaGraphDestroy(graph));
  if (wait) {
    check_cuda(cudaEventSynchronize(view.completion));
  }
}

void check(const char* path, bool force_first, bool borrow) {
  Producer producer;
  auto& rows = producer.rows;
  const auto x = upload<double>({0., 0., 0., 1.3, 0.2, 0., 6., 1.8, 0.5});
  const auto neighbors = upload<int>({1, 2, 0, 2, 0, 1});
  const auto degree = upload<int>({2, 2, 2});
  const auto types = upload<int>({1, 2, 2});
  const auto map = upload<int>({0, 1});
  Array<unsigned long long> ticket("ticket", 1), status("status", 1);
  Array<std::int64_t> model_type("types", 3), ptr("ptr", 4);
  Array<int4> packed("images", 3);
  Array<double> force("force", 9), seed("seed", 3), energy("energy", 3),
      virial("virial", 9);
  // A full list of six directed edges outgrows the three-slot trace minimum.
  rows.source = decltype(rows.source)("source", 3);
  rows.refresh = decltype(rows.refresh)("refresh");
  CompactDirectRefresh state{};
  state.active = 3;
  Kokkos::deep_copy(rows.refresh, state);
  constexpr double scale = 0x1p24;
  auto* refresh = rows.refresh.data();
  auto& in = rows.input;
  in = {x.data(),
        3,
        1,
        neighbors.data(),
        2,
        1,
        degree.data(),
        types.data(),
        map.data(),
        nullptr,
        3,
        3,
        3,
        &refresh->active,
        0.,
        16.,
        nullptr,
        refresh,
        0,
        ticket.data(),
        status.data(),
        model_type.data(),
        ptr.data(),
        rows.source.data(),
        rows.source.extent(0),
        packed.data(),
        scale};
  deepmd::DeepPot model(path, 0);
  require(model.supports_direct_graph(), "expected a direct energy model");
  const auto stream = Kokkos::Experimental::partition_space(Space(), 1).front();
  const std::int64_t mapped[] = {0, 1};
  constexpr double marker = -12345.25;
  std::array<double, 9> reference{};
  std::uint64_t generation = 0;
  // Warm and capture both slots with two edges, then move the third atom
  // into range without rebuilding. Repeat the rejected mode on pass one.
  for (int pass = -10; pass <= 12; ++pass) {
    if (pass == 0) {
      Kokkos::deep_copy(Kokkos::subview(x, 6), 0.4);
    }
    const bool only = (pass == 0 || pass % 2 != 0) == force_first;
    Kokkos::deep_copy(force, 0.25);
    Kokkos::deep_copy(energy, marker);
    Kokkos::deep_copy(virial, marker);
    deepmd::DirectWriteback sink;
    sink.force_only = only;
    sink.prepare = Producer::prepare;
    sink.buffers = {force.data(), energy.data(),     virial.data(),
                    in.nall,      &refresh->expired, 1.,
                    nullptr,      &refresh->overflow};
    deepmd::DirectEdges edges{in.source,   reinterpret_cast<int*>(in.packed),
                              in.row_ptr,  std::int64_t(in.source_capacity),
                              1.f / scale, 16.,
                              true,        &sink};
    deepmd::DirectGraphView view;
    if (borrow) {
      edges.graphs = &view;
    }
    const auto layout = std::int64_t(rows.generation);
    DP_CanonicalStep step{
        &producer, [](void*, void*) {}, nullptr, nullptr, &layout, 1, mapped,
        2};
    deepmd::DirectEdges::Binding binding(in.source, &edges);
    const auto calls = producer.calls;
    model.compute_canonical_graph_gpu(
        energy.data(), seed.data(), virial.data(), nullptr, in.model_type,
        in.source, DP_CANONICAL_INDEX32, nullptr, in.row_ptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 3, 3, edges.storage,
        stream.cuda_stream(), &step);
    stream.fence();
    if (borrow && (pass == -1 || pass >= 11)) {
      require(view.completion && view.full && view.force_only, "graph view");
      require(pass == 12 ? view.generation == generation
                         : view.generation > generation,
              "graph generation");
      generation = view.generation;
      Kokkos::deep_copy(force, 0.25);
      Kokkos::deep_copy(energy, marker);
      Kokkos::deep_copy(virial, marker);
      replay_child(view, only, true);
    }
    require(sink.written && sink.force_only_launched == only, "writeback mode");
    const auto f =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), force);
    const auto e =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), energy);
    const auto v =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), virial);
    const auto row =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ptr);
    for (int i = 0; i < 4; ++i) {
      const int end = pass < 0 ? std::min(i, 2) : std::min(2 * i, pass ? 6 : 3);
      require(row(i) == end, "unbounded CSR row");
    }
    const bool untouched = only || !pass;
    bool nonzero = false;
    for (int i = 0; i < 9; ++i) {
      require(std::isfinite(v(i)) && (v(i) == marker) == untouched, "virial");
      if (i < 3) {
        require(std::isfinite(e(i)) && (e(i) == marker) == untouched, "energy");
      }
      if (!pass) {
        require(f(i) == 0.25, "partial forces escaped a rejected fill");
      } else if (pass == -10 || pass == 1) {
        reference[i] = f(i);
      } else {
        require(std::abs(f(i) - reference[i]) < 1e-8, "different force");
      }
      nonzero |= std::abs(f(i) - 0.25) > 1e-10;
    }
    require(!pass || nonzero, "no force applied");
    if (!pass) {
      Kokkos::deep_copy(state, rows.refresh);
      require(state.overflow == 6 && state.expired, "missing edge count");
    }
    require(rows.retry() == !pass && rows.generation == (pass >= 0),
            "unexpected resize");
    if (pass == 0 || pass >= 11) {
      require(producer.calls == calls, "missing replay");
    }
    // Destroy both streams before the model. No caller fence covers this use.
    if (borrow && pass == 12) {
      replay_child(view, only, false);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard guard;
  const bool borrow = argc > 1 && std::string(argv[1]) == "--borrow";
  const int first = borrow ? 2 : 1;
  require(argc > first, "expected canonical DPA4C archives");
  check_refresh();
  for (int i = first; i < argc; ++i) {
    check(argv[i], false, borrow);
    check(argv[i], true, borrow);
    if (borrow) {
      std::cout << "Passed borrowed child lifetime " << argv[i] << '\n';
    }
    std::cout << "Passed full and force-only retry and replay " << argv[i]
              << std::endl;
  }
}
