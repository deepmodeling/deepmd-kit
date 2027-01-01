// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <deque>
#include <memory_resource>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "device/nv/math/training_scalar.cuh"
#include "device/nv/train/graph/graph.h"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace deepmd::training {

using workspace::check_cuda;
using workspace::require;
using workspace::WorkspaceArena;

// The program precision selects compact storage and GEMM input types.
// Full-precision fields and accumulators are independent of this selection.
enum class Precision : uint8_t { FP32, BF16, FP16 };

__host__ __device__ constexpr bool reduced(Precision p) {
  return p != Precision::FP32;
}

#ifdef __CUDACC__
template <Precision P>
using StorageType = std::conditional_t<
    P == Precision::FP32,
    float,
    std::conditional_t<P == Precision::FP16, __half, __nv_bfloat16>>;

template <class Fn>
inline void dispatch_reduced(Precision p, Fn fn) {
  if (p == Precision::FP16) {
    fn(std::integral_constant<Precision, Precision::FP16>{});
  } else {
    fn(std::integral_constant<Precision, Precision::BF16>{});
  }
}

template <class Fn>
inline void dispatch_precision(Precision p, Fn fn) {
  if (reduced(p)) {
    dispatch_reduced(p, fn);
  } else {
    fn(std::integral_constant<Precision, Precision::FP32>{});
  }
}
#endif

// A replayed edge intermediate reconstructs its primal adjoint in the dual
// reverse pass. A retained node reads the same adjoint from the forward tape.
struct Field {
  float *v = nullptr, *d = nullptr, *g = nullptr, *h = nullptr;
  Index rows = 0;
  int width = 0;
  bool reconstruct = false;
  Precision precision = Precision::FP32;
  bool exclusive = false;
  bool parameter = false;
  bool full_adjoint = false;
  bool has_tangent = false;

  __host__ __device__ Index size() const { return rows * width; }
  __host__ __device__ bool packed() const { return reduced(precision); }
  __host__ __device__ Precision grad_precision() const {
    return full_adjoint ? Precision::FP32 : precision;
  }
  __host__ __device__ bool packed_grad() const {
    return reduced(grad_precision());
  }

#ifdef __CUDACC__
  __device__ static float read(const float* p, Index i, Precision type) {
    if (type == Precision::FP16) {
      return __half2float(reinterpret_cast<const __half*>(p)[i]);
    }
    if (type == Precision::BF16) {
      return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
    }
    return p[i];
  }

  __device__ static void write(float* p, Index i, float x, Precision type) {
    if (type == Precision::FP16) {
      reinterpret_cast<__half*>(p)[i] = __float2half_rn(x);
    } else if (type == Precision::BF16) {
      reinterpret_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(x);
    } else {
      p[i] = x;
    }
  }

  __device__ float load(const float* p, Index i) const {
    return read(p, i, precision);
  }

  __device__ void store(float* p, Index i, float x) const {
    write(p, i, x, precision);
  }

  template <class S>
  __device__ S get(Index i) const {
    if constexpr (std::is_same_v<S, D>) {
      return {load(v, i), d ? load(d, i) : 0.f};
    } else {
      return load(v, i);
    }
  }

  template <class S>
  __device__ S grad(Index i) const {
    if constexpr (std::is_same_v<S, D>) {
      return {g ? read(g, i, grad_precision()) : 0.f,
              h ? read(h, i, grad_precision()) : 0.f};
    } else {
      return read(g, i, grad_precision());
    }
  }

  template <class S>
  __device__ void put(Index i, S value) const {
    if constexpr (std::is_same_v<S, D>) {
      if (reconstruct) {
        store(v, i, value.v);
      }
      store(d, i, value.d);
    } else {
      store(v, i, value);
    }
  }

  template <class S>
  __device__ bool active() const {
    return std::is_same_v<S, D> ? h != nullptr : g != nullptr;
  }

  // An exclusively owned cotangent has no earlier contribution to read.
  template <class S>
  __device__ void set_grad(Index i, S value) const {
    if constexpr (std::is_same_v<S, D>) {
      if (reconstruct && g) {
        write(g, i, value.v, grad_precision());
      }
      if (h) {
        write(h, i, value.d, grad_precision());
      }
    } else if (g) {
      write(g, i, value, grad_precision());
    }
  }

  template <class S>
  __device__ void add(Index i, S value) const {
    if constexpr (std::is_same_v<S, D>) {
      if (reconstruct && g) {
        write(g, i, read(g, i, grad_precision()) + value.v, grad_precision());
      }
      if (h) {
        write(h, i, read(h, i, grad_precision()) + value.d, grad_precision());
      }
    } else if (g) {
      write(g, i, read(g, i, grad_precision()) + value, grad_precision());
    }
  }

  // One lane owns this contribution. Only fields with other consumers
  // can have a live cotangent on entry.
  template <class S>
  __device__ void contribute(Index i, S value) const {
    if (exclusive) {
      set_grad(i, value);
    } else {
      add(i, value);
    }
  }

  template <class S>
  __device__ void atomic_add(Index i, S value) const {
    if (packed_grad()) {
      __trap();
    }
    if constexpr (std::is_same_v<S, D>) {
      if (reconstruct && g) {
        atomicAdd(g + i, value.v);
      }
      if (h) {
        atomicAdd(h + i, value.d);
      }
    } else if (g) {
      atomicAdd(g + i, value);
    }
  }
#endif
};

// Externally owned weights have the same host planning metadata as computed
// values. Device kernels receive only the Field base of a slot.
enum class Storage {
  External,
  Node,
  Temporary,
  Anchor,
  Parameter,
  Constant,
  View
};

enum class Adjoint { Separate, OutputOnly, LastUse };

struct Slot : Field {
  Slot() = default;
  Slot(float* data, Index n, int width)
      : Field{data, nullptr, nullptr, nullptr, n, width} {
    parameter = true;
  }

  Storage storage = Storage::External;
  Adjoint adjoint = Adjoint::Separate;
  bool assigned = false;
  bool needs_clear() const { return !(exclusive || assigned); }
  Slot* replacement = nullptr;
  bool crosses_stage = false;
  // A successor reads the value before replay and produces cotangents
  // that must survive replay. Only stage-local fields can alias the two.
  Adjoint stage_adjoint() const {
    return crosses_stage ? Adjoint::Separate : adjoint;
  }
  bool geometric = false;
  // Zero input conversions can still require a packed output cotangent.
  Index operand_count = -1;
  Index offset = 0;
  Slot* base = nullptr;
};

using Var = Slot*;

enum class Head { Energy, Property, Descriptor };

struct Config {
  static constexpr int force = 1;
  static constexpr int virial = 2;
  static constexpr int force_mag = 4;

  int ntypes, blocks;
  Precision precision;
  bool state, electronic;
  Head head;
  int fields;
  bool requires_l1, coupled;
  float rcut, eps;
  int channels{}, lmax{};
};

enum class Pass { Forward, Reverse, Tangent, Pullback };

struct Run {
  Pass pass;
  cudaStream_t stream;
  float* scratch;
  void* workspace;
  size_t workspace_bytes;
  float* operands;
  bool tf32;
  int device;
  cublasLtHandle_t handle;
  void projection(
      Field x, Field w, Field y, Index batch, int output_offset = 0) const;
  // Degree zero has its own width. Consecutive positive-degree panels
  // share a channel layout and occupy contiguous spans in each field.
  void project_groups(const Field* x,
                      const Field* w,
                      const Field* y,
                      int count,
                      Index batch) const;
  bool dual() const { return pass == Pass::Tangent || pass == Pass::Pullback; }
  bool reverse() const {
    return pass == Pass::Reverse || pass == Pass::Pullback;
  }
  void gemm(const float* a,
            const float* b,
            float* y,
            Index batch,
            Index m,
            Index n,
            Index k,
            bool ta,
            bool tb,
            bool add,
            Precision precision,
            bool broadcast_a = false) const;
};

template <class Fn>
inline void dispatch(Run run, Fn fn) {
  if (run.dual()) {
    if (run.reverse()) {
      fn(D{}, std::true_type{});
    } else {
      fn(D{}, std::false_type{});
    }
  } else {
    if (run.reverse()) {
      fn(float{}, std::true_type{});
    } else {
      fn(float{}, std::false_type{});
    }
  }
}

struct Inputs {
  size_t first_active = 0;
  std::vector<Slot> weights;
  struct Buffer {
    std::variant<const float*, const double*, const Index*, const bool*> data;
    Index size;
  };
  std::vector<Buffer> buffers;
  std::vector<Index> integers;
  std::vector<double> reals;
  size_t int_index = 0, real_index = 0;

  int integer();
  float real();
  Config read_config(bool coupled, Pass pass);

  template <class T>
  static T& next(std::vector<T>& items, size_t& index, const char* name) {
    if (index >= items.size()) {
      throw std::invalid_argument(std::string("Missing CUDA training ") + name +
                                  " at index " + std::to_string(index) +
                                  ", received " + std::to_string(items.size()));
    }
    return items[index++];
  }
};

class Program {
 public:
  using Builder = void (*)(Program&);
  Program(Graph graph, Inputs inputs, Pass pass, Builder build, Config config);
  const Graph graph;
  const Pass pass;
  Config cfg;
  Var edge{}, descriptor{}, l1{}, output{}, degree{}, moment{};
  const float* spin{};
  const bool* spin_mask{};

  // Physical outputs determine the saved layout independently of which
  // cotangents reach the subsequent parameter pullback.
  bool physical() const { return cfg.fields != 0; }
  bool value_only() const { return pass == Pass::Forward && !physical(); }

  void stage(std::initializer_list<Var> outputs = {});
  void start_fitting(Var features);
  Var weight();
  Var prepare_weight(Var w, Index count);
  template <class T>
  const T* buffer(Index size = -1) {
    const auto index = buffer_index_;
    const auto& tensor = Inputs::next(inputs_.buffers, buffer_index_, "buffer");
    const auto* value = std::get_if<const T*>(&tensor.data);
    if (!value) {
      throw std::invalid_argument("Unexpected dtype for CUDA training buffer " +
                                  std::to_string(index));
    }
    if (size >= 0 && tensor.size != size) {
      throw std::invalid_argument(
          "CUDA training buffer " + std::to_string(index) + " has " +
          std::to_string(tensor.size) + " elements. Expected " +
          std::to_string(size) + ".");
    }
    return *value;
  }
  int integer() { return inputs_.integer(); }
  float real() { return inputs_.real(); }

  Var node(Index rows, int width);
  Var temp(Index rows, int width);
  Var compact(Var x);
  Var compact_values(Var x);
  Var residual(Var x);
  Var exclusive(Var x);
  Var overwrite(Var x);
  Var inplace(Var x);
  Var matrix_result(Var x, Var w, Index rows, int width);
  Var anchor(Var x);
  Var output_only(Var x);
  Var consume(Var x);
  Var result(Index rows, int width);
  Var constant(const float* ptr, Index rows, int width);
  Var reshape(Var x, Index rows, int width);
  Var weight_rows(Var w, Index first, Index rows);
  void scratch(Index count) { scratch_ = std::max(scratch_, count); }

  // Kernel arguments live in one host arena for the duration of the call.
  // The stage owns the launch order for each traversal.
  template <class Kernel>
  void step(Var y, Kernel kernel) {
    if (y->size()) {
      record(y, kernel, false);
    }
  }
  template <class Kernel>
  void projection(Var y, Kernel kernel) {
    if (y->size()) {
      record(y, kernel, true);
    }
  }
  // The first nonempty output schedules the entire kernel. All nonempty
  // outputs must have the same traversal and retention requirements.
  template <class Kernel>
  void step(std::initializer_list<Var> outputs, Kernel kernel) {
    for (Var y : outputs) {
      if (y && y->size()) {
        record(y, kernel, false);
        break;
      }
    }
  }

  // A parameter-only subexpression is independent of the displacement
  // tangent and has no role in the force-producing reverse traversal.
  class Scope {
   public:
    explicit Scope(int& depth) : depth_(depth) { ++depth_; }
    ~Scope() { --depth_; }
    Scope(const Scope&) = delete;

   private:
    int& depth_;
  };
  Scope temporary() { return Scope(depth_); }
  Scope parameters() { return Scope(parameters_); }
  Scope coordinates() { return Scope(coordinates_); }
  Scope strict_fp32() { return Scope(strict_); }

  Var mm(Var a,
         Var b,
         Precision precision = Precision::FP32,
         bool transpose_b = false);
  Var mm_columns(Var a,
                 Var b,
                 int offset,
                 Precision precision = Precision::FP32,
                 Index batch = 1,
                 int width = 0);
  Var bmm(Var a,
          Var b,
          Index batch,
          Precision precision = Precision::FP32,
          bool transpose_b = false,
          bool interleaved_b = false,
          bool transpose_a = false);
  Var ffn_compose(Var up, Var left, Var right, Precision precision);
  Var angular(Var x,
              Var w,
              int l,
              Precision precision = Precision::FP32,
              Var residual = nullptr,
              bool first_write = false);
  Var slice(Var x, int first, int width);
  Var add_bias(Var projection, Var bias);
  Var add(Var x, Var y);
  Var mul(Var x, Var y);
  Var scale(Var x, float factor);
  Var silu(Var x);
  Var sigmoid(Var x);
  Var tanh(Var x);
  Var swiglu(Var x, bool right_gate = false);
  Var cat(const std::vector<Var>& xs);
  Var gather(Var x, const Index* index, Index count);

  Index tape_bytes();
  void allocate(WorkspaceArena& work,
                WorkspaceArena& tape,
                Index block_size,
                Index sweep_bytes);
  const std::vector<Index>& workspace_offsets() const { return offsets_; }
  void bind(const std::vector<char*>& storage,
            const std::vector<float*>& gradients);
  void resume(WorkspaceArena& sweep, const std::vector<float*>& gradients);
  void clear_adjoint(cudaStream_t stream);
  void retain_edges(bool retain) { retain_edges_ = retain; }
  void evaluate(Run run);
  void reverse(Run run);
  Index scratch_size() const { return scratch_; }
  Index operand_size() const { return operands_; }
  // Packed matrices use eight-element alignment for cuBLASLt.
  static Index packed_size(Index count, bool packed) {
    return packed ? 0 : ((count + 7) & ~Index(7));
  }
  void operands(Var result, Index count);

 private:
  struct Launch {
    void (*invoke)(const void*, Run);
    const void* args;
    Pass pass;
    bool strict;
    void operator()(Run run) const {
      run.pass = pass;
      run.tf32 &= !strict;
      invoke(args, run);
    }
  };
  static void launch(const std::vector<Launch>& kernels, Run run);
  struct Region {
    float* start = nullptr;
    Index count = 0;
    void clear(cudaStream_t stream) const;
  };
  struct Stage {
    size_t begin, end;
    bool retained = false;
    Region gradients;
    std::vector<Launch> evaluation, adjoint, restore;
  };
  struct Binding {
    Slot* output;
    Launch call;
    bool matrix;
  };
  template <class Kernel>
  void record(Var y, Kernel kernel, bool matrix) {
    static_assert(std::is_trivially_destructible_v<Kernel>);
    auto* args = storage_.allocate(sizeof(Kernel), alignof(Kernel));
    auto invoke = [](const void* data, Run r) {
      (*static_cast<const Kernel*>(data))(r);
    };
    bindings_.push_back(
        {y,
         {invoke, new (args) Kernel(kernel), Pass::Forward, strict_ != 0},
         matrix});
  }
  bool retain_edges_ = false;
  std::pmr::monotonic_buffer_resource storage_;
  std::vector<Binding> bindings_;
  Inputs inputs_;
  size_t weight_index_ = 0, buffer_index_ = 0;
  Index scratch_ = 0, operands_ = 0;
  int depth_ = 0, parameters_ = 0, coordinates_ = 0, strict_ = 0;
  std::deque<Slot> slots_;
  std::vector<Stage> stages_;
  std::vector<Index> offsets_;
  Region node_gradients_{}, edge_gradients_{};
  struct Weight {
    Var source, converted;
  };
  std::vector<Weight> weights_;
  void layout_tape(WorkspaceArena& tape);
  void allocate_local(Stage& stage, WorkspaceArena& work);
  void bind_aliases(const std::vector<float*>& gradients);
  void pack_weights(Run run) const;
  Var make(Index rows, int width, Storage storage);
  Var view(Var x, Index rows, int width, Index offset);
};

}  // namespace deepmd::training
