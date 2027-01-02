// SPDX-License-Identifier: LGPL-3.0-or-later
#include "device/nv/dispatch/device_profile.h"
#include "device/nv/math/linear/contraction.cuh"
#include "device/nv/math/linear/transpose_planes.cuh"
#include "device/nv/train/traversal/program.cuh"

namespace deepmd::training {
namespace {

using training::lt::Layout;
using training::lt::Product;

constexpr int threads = 256;

int grid(Index n) {
  return std::min<Index>((n + threads - 1) / threads, 65535);
}

// The physical reverse keeps separate node gradients on the tape.
// The ordinary loss and mixed reverse already share a residual adjoint.
__global__ void residual_gradient(Field skip, Field output) {
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
       i < output.size(); i += Index(gridDim.x) * blockDim.x) {
    skip.contribute(i, output.grad<float>(i));
  }
}

struct Sheet {
  const float* data;
  Index count, columns = 0, pitch = 0;
  bool packed = false;

  __device__ Index source(Index i) const {
    if (!columns) {
      return i;
    }
    const Index row = i / columns, col = i % columns;
    return row * pitch + col;
  }
};

struct Copy {
  Sheet sheet;
  void* dst;

  template <class T, bool Vector>
  __device__ void store(Index i) const {
    if constexpr (Vector) {
      struct alignas(8) Packet {
        T x, y, z, w;
      };
      const auto a =
          *reinterpret_cast<const float4*>(sheet.data + sheet.source(i * 4));
      static_cast<Packet*>(dst)[i] = {T(a.x), T(a.y), T(a.z), T(a.w)};
    } else {
      static_cast<T*>(dst)[i] = T(sheet.data[sheet.source(i)]);
    }
  }
};

// Each table fits in the kernel parameter area on all supported CUDA
// architectures. The prefix of CTA counts supports different matrix sizes
// without transferring a pointer array through a host staging allocation.
struct WeightTable {
  struct Row {
    const float* src;
    void* dst;
    Index size;
    Index first;
  };
  // CUDA 12.1 raises the kernel argument limit from 4 KiB to 32 KiB.
  static constexpr int capacity = CUDART_VERSION >= 12010 ? 256 : 120;
  Row rows[capacity];
  int count;
};

template <class T>
__global__ void convert_weights(const __grid_constant__ WeightTable table) {
  int lo = 0, hi = table.count;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) / 2;
    if (table.rows[mid].first <= blockIdx.x) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const auto row = table.rows[lo];
  const Index i = (Index(blockIdx.x) - row.first) * blockDim.x + threadIdx.x;
  if (4 * i < row.size) {
    const Copy copy{{row.src, row.size}, row.dst};
    if (!(reinterpret_cast<uintptr_t>(row.src) & 15)) {
      copy.store<T, true>(i);
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        copy.store<T, false>(4 * i + k);
      }
    }
  }
}

// A reverse contraction uses the same reduced-precision cotangent for
// both matrix gradients. The three inputs are staged in one traversal.
template <class T, bool Vector>
__global__ void pack(Copy a, Copy b, Copy c, Index rows) {
  constexpr int width = Vector ? 4 : 1;
  const Index first = a.sheet.count / width;
  const Index second = first + b.sheet.count / width;
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < rows;
       i += Index(gridDim.x) * blockDim.x) {
    if (i < first) {
      a.store<T, Vector>(i);
    } else if (i < second) {
      b.store<T, Vector>(i - first);
    } else {
      c.store<T, Vector>(i - second);
    }
  }
}

struct Operands {
  const void *x, *w, *g;
};

Operands operands_for(
    Run r, Precision precision, Sheet x, Sheet w, Sheet g = {}) {
  if (!reduced(precision)) {
    return {x.data, w.data, g.data};
  }
  auto* buf = reinterpret_cast<uint16_t*>(r.operands);
  bool vector = true;
  Index count = 0;
  auto select = [&](Sheet a) -> Copy {
    const auto size = Program::packed_size(a.count, !a.data || a.packed);
    if (!size) {
      return {};
    }
    vector &= !((a.count | a.columns | a.pitch) & 3) &&
              !(reinterpret_cast<uintptr_t>(a.data) & 15);
    auto* dst = buf;
    buf += size;
    count += a.count;
    return {a, dst};
  };
  const auto a = select(x), b = select(w), c = select(g);
  if (count) {
    dispatch_reduced(precision, [&](auto type) {
      using T = StorageType<type.value>;
      if (vector) {
        pack<T, true>
            <<<grid(count / 4), threads, 0, r.stream>>>(a, b, c, count / 4);
      } else {
        pack<T, false><<<grid(count), threads, 0, r.stream>>>(a, b, c, count);
      }
    });
  }
  return {x.packed ? static_cast<const void*>(x.data) : a.dst,
          w.packed ? static_cast<const void*>(w.data) : b.dst,
          g.packed ? static_cast<const void*>(g.data) : c.dst};
}

// All products accumulate in FP32. cuBLASLt writes the result or increments
// the destination directly, including strided slices of an existing adjoint.
bool multiply(Run r,
              Index batch,
              Index m,
              Index n,
              Index k,
              bool ta,
              bool tb,
              bool add,
              Precision precision,
              const void* a,
              Layout left,
              const void* b,
              Layout right,
              void* c,
              Layout out,
              bool packed_out = false,
              training::lt::MatrixBases bases = {},
              const void* residual = nullptr) {
  if (!batch || !m || !n) {
    return true;
  }
  const auto dtype = precision == Precision::FP16   ? CUDA_R_16F
                     : precision == Precision::BF16 ? CUDA_R_16BF
                                                    : CUDA_R_32F;
  const auto compute = !reduced(precision) && r.tf32
                           ? CUBLAS_COMPUTE_32F_FAST_TF32
                           : CUBLAS_COMPUTE_32F;
  const Product product{m,       n,
                        k,       batch,
                        left,    right,
                        out,     out,
                        dtype,   packed_out ? dtype : CUDA_R_32F,
                        compute, ta,
                        tb,      add || residual != nullptr,
                        bases,   r.workspace_bytes};
  // In-place additions need trial storage separate from the running sum.
  // The high end of the workspace can hold a compact weight-gradient map.
  const bool in_place = add && !residual;
  size_t bytes = 0;
  if (in_place && !product.indirect()) {
    const size_t element = packed_out ? 2 : 4;
    const size_t extent = (batch - 1) * out.stride + (m - 1) * out.ld + n;
    bytes = (extent * element + 255) / 256 * 256;
  }
  constexpr double search_threshold = 1u << 25;
  const bool eligible = double(m) * n * k * batch >= search_threshold &&
                        !(in_place && product.indirect()) &&
                        bytes <= r.workspace_bytes;
  auto benchmark = [&](auto trial) {
    const size_t available = r.workspace_bytes - bytes;
    auto* tail = static_cast<char*>(r.workspace) + available;
    trial(in_place ? tail : c, available);
  };
  return training::lt::multiply(r.handle, r.device, r.stream, r.workspace,
                                product, a, b, residual ? residual : c, c,
                                benchmark, eligible);
}

// Long reductions on narrow maps need parallelism along the node
// axis. The tile estimate targets two waves with at least one CTA's
// worth of rows per partition.
Index weight_partitions(
    Index rows, Index k, Index n, Index batch, Precision precision) {
  if (rows < std::max(32 * std::min(k, n), threads * batch)) {
    return 1;
  }
  const Index tiles = batch * ((k + 63) / 64) * ((n + 63) / 64);
  const Index sm = current_device_caps().sm_count;
  if (reduced(precision) && tiles >= sm) {
    return 1;
  }
  const Index target = 2 * sm;
  return std::min(rows / threads, (target + tiles - 1) / tiles);
}

// A long SIMT input-gradient product can reuse one transposed weight
// across the coordinate and mixed adjoints. The angular pointer array
// occupies the prefix of the same scratch allocation.
struct InputProjection {
  Index offset = -1;
  const float* weight = nullptr;

  void plan(Program& p,
            Precision precision,
            Var w,
            Index rows,
            Index k,
            Index n,
            Index batch,
            Index prefix = 0) {
    if (!p.value_only() && precision == Precision::FP32 && w->parameter &&
        rows >= 4 * k && k <= 2 * n && batch > 0 && batch <= 65535) {
      offset = (prefix + 3) / 4 * 4;
      p.scratch(offset + batch * k * n);
    }
  }
};

struct Contraction {
  Index batch, m, n, k;
  Layout left, right, out;
  bool transpose_x, transpose_w;
  Precision precision;
  Index columns = 0;
  bool packed_x = false, packed_y = false;
  bool packed_dx = false;
  bool exclusive_x = false, exclusive_w = false;
  bool packed_w = false;
  InputProjection dx_map{};

  Sheet input(const float* x) const {
    return {x, batch * m * k, columns, left.ld, packed_x};
  }
  Layout packed_left() const {
    return reduced(precision) && columns && !packed_x ? Layout{k, m * k} : left;
  }

  void product(
      Run r, const float* x, const float* w, float* y, bool add) const {
    const auto op = operands_for(r, precision, input(x),
                                 {w, batch * k * n, 0, 0, packed_w});
    multiply(r, batch, m, n, k, transpose_x, transpose_w, add, precision, op.x,
             packed_left(), op.w, right, y, out, packed_y);
  }

  void adjoint(Run r,
               const float* x,
               const float* w,
               const float* g,
               float* dx,
               float* dw) const {
    if (!dx && !dw) {
      return;
    }
    const auto op =
        operands_for(r, precision, input(dw ? x : nullptr),
                     {dx ? w : nullptr, batch * k * n, 0, 0, packed_w},
                     {g, batch * m * n, 0, 0, packed_y});
    if (dx) {
      if (dx_map.weight) {
        multiply(r, batch, m, k, n, false, false, !exclusive_x, precision, op.g,
                 out, dx_map.weight, {k, n * k}, dx, left, packed_dx);
      } else if (transpose_x) {
        multiply(r, batch, k, m, n, transpose_w, true, !exclusive_x, precision,
                 op.w, right, op.g, out, dx, left, packed_dx);
      } else {
        multiply(r, batch, m, k, n, false, !transpose_w, !exclusive_x,
                 precision, op.g, out, op.w, right, dx, left, packed_dx);
      }
    }
    if (!dw) {
      return;
    }
    if (transpose_w) {
      multiply(r, batch, n, k, m, true, transpose_x, !exclusive_w, precision,
               op.g, out, op.x, packed_left(), dw, right);
      return;
    }
    // Separating the foci lets cuBLASLt split the long FP32 reduction
    // while the primal and input gradient remain batched.
    const auto a = packed_left();
    if (!reduced(precision) && batch > 1 && !transpose_x &&
        weight_partitions(m, k, n, batch, precision) > 1) {
      for (Index f = 0; f < batch; ++f) {
        multiply(r, 1, k, n, m, true, false, !exclusive_w, Precision::FP32,
                 static_cast<const float*>(op.x) + f * a.stride, a,
                 static_cast<const float*>(op.g) + f * out.stride, out,
                 dw + f * right.stride, right);
      }
    } else {
      multiply(r, batch, k, n, m, !transpose_x, false, !exclusive_w, precision,
               op.x, a, op.g, out, dw, right);
    }
  }
};

// The ordinary angular state has one map per degree, starting at zero.
// Positive-degree receiver moments have one per (degree, focus). Each
// map covers 2l+1 equal-sized batches, so both layouts share the same
// pointer table and weight reduction.
struct OrderLayout {
  int first = 0, foci = 1;

  __host__ __device__ int degree(int map) const { return first + map / foci; }

  __host__ __device__ int begin(int map) const {
    const int l = degree(map);
    return (l * l - first) * foci + (map % foci) * (2 * l + 1);
  }

  __device__ int owner(int q) const {
    const int l = int(sqrtf(float(q / foci + first)));
    const int focus = (q - (l * l - first) * foci) / (2 * l + 1);
    return (l - first) * foci + focus;
  }
};

#if CUDART_VERSION >= 13000
__global__ void order_matrices(const void* x,
                               const void* w,
                               void* y,
                               Index dim,
                               Index sx,
                               Index sw,
                               Index sy,
                               const void** pointers,
                               const void* residual,
                               OrderLayout layout) {
  for (Index q = threadIdx.x; q < dim; q += blockDim.x) {
    const int l = layout.owner(q);
    pointers[q] = static_cast<const char*>(x) + q * sx;
    pointers[dim + q] = static_cast<const char*>(w) + l * sw;
    pointers[2 * dim + q] = static_cast<char*>(y) + q * sy;
    if (residual) {
      pointers[3 * dim + q] = static_cast<const char*>(residual) + q * sy;
    }
  }
}
#endif

__global__ void reduce_orders(const float* partial,
                              float* grad,
                              Index width,
                              bool add,
                              OrderLayout layout,
                              Index dim,
                              Index parts) {
  const int l = layout.degree(blockIdx.y);
  const Index start = layout.begin(blockIdx.y) * width;
  for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < width;
       i += Index(gridDim.x) * blockDim.x) {
    float sum = 0.f;
    for (Index part = 0; part < parts; ++part) {
      const Index base = part * dim * width + start + i;
      for (int j = 0; j <= 2 * l; ++j) {
        sum += partial[base + j * width];
      }
    }
    const Index offset = Index(blockIdx.y) * width + i;
    grad[offset] = add ? grad[offset] + sum : sum;
  }
}

// A degree occupies 2l+1 consecutive rows of every node. Projection
// and adjoint both consume the original order strides. A single batched
// product produces the per-order weight gradients for all degrees.
struct Angular {
  Index nodes, dim, k, n;
  int degree;
  Precision precision;
  bool packed_x = false, packed_y = false;
  bool packed_dx = false;
  bool exclusive_x = false, exclusive_w = false;
  bool packed_w = false;
  InputProjection dx_map{};

  Var residual = nullptr;
  OrderLayout orders{};
  Index partitions = 1;

  int maps() const { return (degree + 1 - orders.first) * orders.foci; }

  Layout sheet(Index width) const {
    return orders.first ? Layout{width, nodes * width}
                        : Layout{dim * width, width};
  }

  // Interleaving the nodes makes (partition, order) a single strided
  // batch with no packing. The remainder adds to the first partition.
  void weight_product(Run r, const Operands& op, bool add) const {
    Layout a = sheet(k), b = sheet(n);
    a.ld *= partitions;
    b.ld *= partitions;
    const Index rows = nodes / partitions;
    const Index count = dim * partitions;
    multiply(r, count, k, n, rows, true, false, add, precision, op.x, a, op.g,
             b, r.scratch, {n, k * n});
    const Index tail = nodes % partitions;
    if (tail) {
      const Index first =
          rows * count *
          (reduced(precision) ? sizeof(uint16_t) : sizeof(float));
      multiply(r, dim, k, n, tail, true, false, true, precision,
               static_cast<const char*>(op.x) + first * k, sheet(k),
               static_cast<const char*>(op.g) + first * n, sheet(n), r.scratch,
               {n, k * n});
    }
  }

  void project(Run r,
               const void* x,
               const void* w,
               float* y,
               bool transpose,
               bool add) const {
    const void* skip = nullptr;
    if (residual && !transpose && !add) {
      skip = r.dual() ? residual->d : residual->v;
    }
    const Index in = transpose ? n : k;
    const Index cols = transpose ? k : n;
    const bool prepared = transpose && dx_map.weight;
    if (prepared) {
      w = dx_map.weight;
    }
    const bool transpose_weight = transpose && !prepared;
    const Layout left = sheet(in), right{prepared ? k : n, k * n},
                 target = sheet(cols);
    const int bytes = reduced(precision) ? sizeof(uint16_t) : sizeof(float);
    const bool compact = transpose ? packed_dx : packed_y;
    const int output_bytes = compact ? sizeof(uint16_t) : sizeof(float);
#if CUDART_VERSION >= 13000
    if (degree) {
      auto** ptr = reinterpret_cast<const void**>(r.scratch);
      order_matrices<<<1, threads, 0, r.stream>>>(
          x, w, y, dim, left.stride * bytes, right.stride * bytes,
          target.stride * output_bytes, ptr, skip, orders);
      if (multiply(r, dim, nodes, cols, in, false, transpose_weight, add,
                   precision, ptr, left, ptr + dim, right, ptr + dim * 2,
                   target, compact, {x, w, skip ? skip : y, y},
                   skip ? ptr + 3 * dim : nullptr)) {
        return;
      }
    }
#endif
    for (int j = 0; j < maps(); ++j) {
      const Index first = orders.begin(j);
      const auto* a = static_cast<const char*>(x) + first * left.stride * bytes;
      const auto* b = static_cast<const char*>(w) + j * right.stride * bytes;
      const Index offset = first * target.stride * output_bytes;
      auto* dst = reinterpret_cast<char*>(y) + offset;
      const auto* base =
          skip ? static_cast<const char*>(skip) + offset : nullptr;
      multiply(r, 2 * orders.degree(j) + 1, nodes, cols, in, false,
               transpose_weight, add, precision, a, left, b, {right.ld, 0}, dst,
               target, compact, {}, base);
    }
  }

  void product(
      Run r, const float* x, const float* w, float* y, bool add) const {
    const auto op =
        operands_for(r, precision, {x, nodes * dim * k, 0, 0, packed_x},
                     {w, maps() * k * n, 0, 0, packed_w});
    project(r, op.x, op.w, y, false, add);
  }

  void adjoint(Run r,
               const float* x,
               const float* w,
               const float* g,
               float* dx,
               float* dw,
               const float* tangent = nullptr,
               const float* primal_grad = nullptr) const {
    if (!dx && !dw) {
      return;
    }
    const auto op = operands_for(
        r, precision, {dw ? x : nullptr, nodes * dim * k, 0, 0, packed_x},
        {dx ? w : nullptr, maps() * k * n, 0, 0, packed_w},
        {g, nodes * dim * n, 0, 0, packed_y});
    if (dx) {
      project(r, op.g, op.w, dx, true, !exclusive_x);
    }
    if (!dw) {
      return;
    }
    if (!degree) {
      multiply(r, 1, k, n, nodes, true, false, !exclusive_w, precision, op.x,
               sheet(k), op.g, sheet(n), dw, {n, 0});
      return;
    }
    weight_product(r, op, false);
    if (tangent) {
      const auto dual =
          operands_for(r, precision, {tangent, nodes * dim * k, 0, 0, packed_x},
                       {}, {primal_grad, nodes * dim * n, 0, 0, packed_y});
      weight_product(r, dual, true);
    }
    reduce_orders<<<dim3(grid(k * n), maps()), threads, 0, r.stream>>>(
        r.scratch, dw, k * n, !exclusive_w, orders, dim, partitions);
  }
};

// The two products of a dual adjoint share the primal or tangent operands
// with the cotangent of the other argument. A retained input reads its
// first adjoint from the tape; only an ephemeral input reconstructs it.
template <class Op>
void apply(Op op, Run run, Field x, Field w, Field y) {
  // A caller can select compact storage after registering the projection.
  op.packed_x = x.packed();
  op.packed_y = run.reverse() ? y.packed_grad() : y.packed();
  op.packed_dx = x.packed_grad();
  op.exclusive_x = x.exclusive;
  op.exclusive_w = w.exclusive;
  op.packed_w = w.packed();
  require(!w.packed_grad() || (!w.g && !w.h),
          "Matrix gradients of right operands require FP32 storage");
  require((!w.packed() || w.precision == op.precision) &&
              (!x.packed() || x.precision == op.precision) &&
              (!y.packed() || y.precision == op.precision),
          "Invalid compact matrix storage");
  const bool consume = run.reverse() && x.g && x.g == x.v && (w.g || w.h);
  // An angular weight reduction reuses the transpose buffer. When the weight
  // gradient precedes the input gradient, read the original weight directly.
  if (op.dx_map.offset >= 0 && run.reverse() && !run.tf32 &&
      !(std::is_same_v<Op, Angular> && consume) &&
      (run.dual() ? x.h || (x.reconstruct && x.g) : x.g != nullptr)) {
    auto* target = run.scratch + op.dx_map.offset;
    if constexpr (std::is_same_v<Op, Angular>) {
      transpose_planes(w.v, target, op.k, op.n, op.maps(), op.n, op.k * op.n,
                       run.stream);
    } else {
      transpose_planes(w.v, target, op.k, op.n, op.batch, op.right.ld,
                       op.right.stride, run.stream);
    }
    op.dx_map.weight = target;
  }
  // A linear map can consume its sole input in reverse. Read x.v for
  // the first weight product, then x.d for the mixed term while writing
  // x.g over x.v. Only then may x.h replace x.d.
  if (consume) {
    require(!w.d && !w.reconstruct && x.exclusive,
            "An in-place projection requires a static weight");
    auto* dy = run.dual() ? y.h : y.g;
    auto* dw = run.dual() ? w.h : w.g;
    op.adjoint(run, x.v, w.v, dy, nullptr, dw);
    if (run.dual()) {
      op.exclusive_w = false;
      op.adjoint(run, x.d, w.v, y.g, x.g, dw);
    }
    op.adjoint(run, nullptr, w.v, dy, run.dual() ? x.h : x.g, nullptr);
    return;
  }
  switch (run.pass) {
    case Pass::Forward:
      op.product(run, x.v, w.v, y.v, false);
      break;
    case Pass::Tangent:
      require(x.d || w.d, "A matrix tangent requires a differentiated operand");
      if (x.d) {
        op.product(run, x.d, w.v, y.d, false);
      }
      if (w.d) {
        op.product(run, x.v, w.d, y.d, x.d != nullptr);
      }
      break;
    case Pass::Reverse:
      op.adjoint(run, x.v, w.v, y.g, x.g, w.g);
      break;
    case Pass::Pullback:
      if constexpr (std::is_same_v<Op, Angular>) {
        // Finish the primal projection before reusing the pointer
        // workspace for the shared per-order weight reduction.
        if (!w.d && !w.reconstruct && x.d && w.h && op.degree) {
          if (x.reconstruct) {
            op.adjoint(run, nullptr, w.v, y.g, x.g, nullptr);
          }
          op.adjoint(run, x.v, w.v, y.h, x.h, w.h, x.d, y.g);
          break;
        }
      }
      op.adjoint(run, x.v, w.v, y.h, x.h, w.h);
      // The mixed terms add to the first contraction. The reconstructed
      // primal cotangent owns a separate destination.
      op.exclusive_w = false;
      // For a fixed weight the same packed y.g drives both x.g and
      // the tangent contribution x.dᵀ y.g to the weight gradient.
      if (w.d || w.reconstruct) {
        op.exclusive_x = false;
        op.adjoint(run, x.d, w.d, y.g, w.d ? x.h : nullptr,
                   x.d ? w.h : nullptr);
        if (x.reconstruct || w.reconstruct) {
          op.exclusive_x = x.exclusive;
          op.exclusive_w = w.exclusive;
          op.adjoint(run, x.v, w.v, y.g, x.reconstruct ? x.g : nullptr,
                     w.reconstruct ? w.g : nullptr);
        }
      } else {
        op.adjoint(run, x.d, w.v, y.g, x.reconstruct ? x.g : nullptr,
                   x.d ? w.h : nullptr);
      }
      break;
  }
}

Field weight_field(Field w, Var converted) {
  if (converted) {
    w.v = converted->v;
    w.precision = converted->precision;
    w.full_adjoint = true;
  }
  return w;
}

Field offset_field(Field x, Index offset) {
  auto column = [&](float* ptr, bool packed) {
    if (!ptr) {
      return ptr;
    }
    if (!packed) {
      return ptr + offset;
    }
    return reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(ptr) + offset);
  };
  x.v = column(x.v, x.packed());
  x.d = column(x.d, x.packed());
  x.g = column(x.g, x.packed_grad());
  x.h = column(x.h, x.packed_grad());
  return x;
}

}  // namespace

// A converted matrix is a per-call tape value. Its FP32 master remains the
// gradient destination. Only the selected rows enter the degree-zero map.
Var Program::prepare_weight(Var w, Index count) {
  if (!reduced(cfg.precision) || !w->parameter || !count || count % 4) {
    return nullptr;
  }
  for (const auto& item : weights_) {
    if (item.source == w && item.converted->size() >= count) {
      return item.converted;
    }
  }
  auto y = constant(nullptr, count, 1);
  y->parameter = true;
  y->precision = cfg.precision;
  weights_.push_back({w, y});
  return y;
}

void Program::pack_weights(Run run) const {
  if (run.pass != Pass::Forward || weights_.empty()) {
    return;
  }
  WeightTable table{};
  Index blocks = 0;
  auto flush = [&] {
    dispatch_reduced(cfg.precision, [&](auto type) {
      convert_weights<StorageType<type.value>>
          <<<blocks, threads, 0, run.stream>>>(table);
    });
    table.count = 0;
    blocks = 0;
  };
  for (const auto& w : weights_) {
    const Index size = w.converted->size();
    const Index count = (size / 4 + threads - 1) / threads;
    if (table.count == WeightTable::capacity || blocks + count > INT_MAX) {
      flush();
    }
    table.rows[table.count++] = {w.source->v, w.converted->v, size, blocks};
    blocks += count;
  }
  if (blocks) {
    flush();
  }
}

void Run::projection(
    Field x, Field w, Field y, Index batch, int output_offset) const {
  if (!batch || !x.rows) {
    return;
  }
  const Index m = x.rows / batch, k = x.width, n = w.width;
  require(m * batch == x.rows && y.rows == x.rows && w.rows == batch * k &&
              output_offset >= 0 && output_offset + n <= y.width &&
              (y.width == n || x.precision == Precision::FP32),
          "Invalid CUDA projection");
  const Contraction op{batch,
                       m,
                       n,
                       k,
                       {k, m * k},
                       {n, k * n},
                       {y.width, m * y.width},
                       false,
                       false,
                       x.precision};
  apply(op, *this, x, w, offset_field(y, output_offset));
}

void Run::project_groups(const Field* x,
                         const Field* w,
                         const Field* y,
                         int count,
                         Index batch) const {
  if (!batch || !count || !x[0].rows) {
    return;
  }
#if CUDART_VERSION >= 13000
  // The scalar panel is narrower. All remaining panels are contiguous
  // and share their channel dimensions. Flattening the receiver and order
  // axes makes each degree-focus panel a sequence of N-row batches.
  const Index nodes = x[0].rows / batch;
  const Index dim = (count * count - 1) * batch;
  // The pointer table and the product cost two launches. At least
  // three positive degrees amortize this setup.
  if (count > 3 &&
      (x[1].packed() || weight_partitions(nodes, x[1].width, y[1].width, dim,
                                          x[1].precision) == 1)) {
    projection(x[0], w[0], y[0], batch);
    Field a = x[1], b = w[1], c = y[1];
    a.rows = c.rows = nodes * dim;
    b.rows = (count - 1) * batch * a.width;
    Angular op{nodes, dim, a.width, c.width, count - 1, a.precision};
    op.orders = {1, int(batch)};
    apply(op, *this, a, b, c);
    return;
  }
#endif
  for (int i = 0; i < count; ++i) {
    projection(x[i], w[i], y[i], batch);
  }
}

void Run::gemm(const float* a,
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
               bool broadcast_a) const {
  const auto op =
      operands_for(*this, precision, {a, (broadcast_a ? 1 : batch) * m * k},
                   {b, batch * k * n});
  multiply(*this, batch, m, n, k, ta, tb, add, precision, op.x,
           {ta ? m : k, broadcast_a ? 0 : m * k}, op.w, {tb ? k : n, k * n}, y,
           {n, m * n});
}

Var Program::mm(Var x, Var w, Precision precision, bool transpose) {
  return bmm(x, w, 1, precision, transpose);
}

Var Program::mm_columns(
    Var x, Var w, int offset, Precision precision, Index batch, int width) {
  require(batch > 0 && x->rows % batch == 0 && w->width % batch == 0,
          "Invalid interleaved weight batch");
  const Index m = x->rows / batch;
  const Index k = width ? width : w->rows, n = w->width / batch;
  require(k > 0 && k <= w->rows, "Invalid matrix input width");
  require(offset >= 0 && offset + k <= x->width, "Invalid matrix column range");
  auto y = matrix_result(x, w, x->rows, n);
  Var panel = reduced(precision) ? prepare_weight(w, k * w->width) : nullptr;
  if (reduced(precision)) {
    operands(y, packed_size(x->rows * k, x->packed()) +
                    packed_size(k * w->width, panel || w->packed()));
  }
  Contraction op{batch,
                 m,
                 n,
                 k,
                 {x->width, m * x->width},
                 {w->width, n},
                 {n, m * n},
                 false,
                 false,
                 precision,
                 k};
  op.dx_map.plan(*this, precision, w, m, k, n, batch);
  projection(y, [=](Run r) {
    apply(op, r, offset_field(*x, offset), weight_field(*w, panel), *y);
  });
  return y;
}

Var Program::bmm(Var x,
                 Var w,
                 Index batch,
                 Precision precision,
                 bool transpose,
                 bool interleaved,
                 bool transpose_x) {
  require(batch >= 0 && (!batch || x->rows % batch == 0) &&
              (!transpose || (batch && w->rows % batch == 0)) &&
              (!interleaved || (!transpose && batch && w->width % batch == 0)),
          "Invalid batch axis");
  const Index rows = batch ? x->rows / batch : 0;
  const Index m = transpose_x ? x->width : rows;
  const Index k = transpose_x ? rows : x->width;
  const Index n = transpose     ? w->rows / batch
                  : interleaved ? w->width / batch
                                : w->width;
  require(w->size() == batch * k * n && (!transpose || w->width == k),
          "Inconsistent matrix product");
  auto y = matrix_result(x, w, batch * m, n);
  Var panel = reduced(precision) ? prepare_weight(w, w->size()) : nullptr;
  if (reduced(precision)) {
    operands(y, packed_size(x->size(), x->packed()) +
                    packed_size(w->size(), panel || w->packed()));
  }
  Contraction op{batch,
                 m,
                 n,
                 k,
                 {x->width, m * k},
                 {w->width, interleaved ? n : k * n},
                 {n, m * n},
                 transpose_x,
                 transpose,
                 precision};
  if (!transpose_x && !transpose) {
    op.dx_map.plan(*this, precision, w, m, k, n, batch);
  }
  projection(y, [=](Run r) { apply(op, r, *x, weight_field(*w, panel), *y); });
  return y;
}

// The two branches project disjoint column ranges of the same angular map.
// Both projections write directly to their column ranges in the composed
// operand. Its adjoint remains FP32 even when the forward operand is compact.
Var Program::ffn_compose(Var up, Var left, Var right, Precision precision) {
  const Index rows = up->rows;
  const int h = left->width;
  require(up->width == 2 * h && left->rows == h && right->rows == h &&
              right->width == h && h % 4 == 0,
          "Invalid angular branch projection");
  require(!up->has_tangent && !left->has_tangent && !right->has_tangent,
          "Angular branches require coordinate-independent matrices");
  Var output = make(rows, 2 * h, Storage::Parameter);
  Var a = nullptr, b = nullptr, c = nullptr;
  if (reduced(precision)) {
    compact_values(output);
    a = prepare_weight(up, up->size());
    b = prepare_weight(left, left->size());
    c = prepare_weight(right, right->size());
    require(a && b && c, "CUDA branches require parameter matrices");
    operands(output, 0);
  }
  const Layout pair{2 * h, 0}, branch{h, 0};
  step(output, [=](Run run) {
    const auto input = weight_field(*up, a);
    const float* dy = run.dual() ? output->h : output->g;
    const void* gradient =
        run.reverse() ? operands_for(run, precision, {dy, output->size()}, {}).x
                      : nullptr;
    const Index stride =
        h * (reduced(precision) ? sizeof(uint16_t) : sizeof(float));
    auto project = [&](Field w, Index offset) {
      const auto* x = reinterpret_cast<const char*>(input.v) + offset * stride;
      if (!run.reverse()) {
        auto* y = reinterpret_cast<char*>(output->v) + offset * stride;
        multiply(run, 1, rows, h, h, false, false, false, precision, x, pair,
                 w.v, branch, y, pair, reduced(precision));
        return;
      }
      const auto* g = static_cast<const char*>(gradient) + offset * stride;
      auto* dx = run.dual() ? up->h : up->g;
      if (dx) {
        multiply(run, 1, rows, h, h, false, true, true, precision, g, pair, w.v,
                 branch, dx + offset * h, pair);
      }
      auto* dw = run.dual() ? w.h : w.g;
      if (dw) {
        multiply(run, 1, h, h, rows, true, false, !w.exclusive, precision, x,
                 pair, g, pair, dw, branch);
      }
    };
    project(weight_field(*left, b), 0);
    project(weight_field(*right, c), 1);
  });
  return output;
}

Var Program::angular(
    Var x, Var w, int l, Precision precision, Var skip, bool first_write) {
  const Index dim = (l + 1) * (l + 1);
  const Index k = x->width / dim, n = w->width;
  require(x->width == k * dim && (l ? w->rows == (l + 1) * k : w->rows >= k),
          "Invalid angular projection");
  require(!skip || (skip->rows == x->rows && skip->width == dim * n &&
                    !skip->packed()),
          "Invalid angular residual");
  auto y = skip ? residual(skip) : matrix_result(x, w, x->rows, dim * n);
  Angular op{x->rows, dim, k, n, l, precision};
  op.residual = skip;
  Var panel = reduced(precision) ? prepare_weight(w, (l + 1) * k * n) : nullptr;
  if (reduced(precision)) {
    operands(y, packed_size(x->size(), x->packed()) +
                    packed_size((l + 1) * k * n, panel || w->packed()));
  }
  const Index pointers = (skip ? 4 : 3) * dim * sizeof(void*) / sizeof(float);
  op.dx_map.plan(*this, precision, w, x->rows, k, n, l + 1, pointers);
  if (l) {
    scratch(pointers);
    // The physical reverse also differentiates a coordinate-dependent map.
    if (pass != Pass::Forward || (physical() && w->has_tangent)) {
      op.partitions = weight_partitions(x->rows, k, n, dim, precision);
      scratch(op.partitions * dim * k * n);
    }
  }
  if (first_write) {
    overwrite(x);
  }
  projection(y, [=](Run r) {
    Field input = *x;
    input.exclusive |= first_write;
    apply(op, r, input, weight_field(*w, panel), *y);
    if (skip && r.pass == Pass::Reverse && skip->g != y->g) {
      residual_gradient<<<grid(y->size()), threads, 0, r.stream>>>(*skip, *y);
    }
  });
  return y;
}

}  // namespace deepmd::training
