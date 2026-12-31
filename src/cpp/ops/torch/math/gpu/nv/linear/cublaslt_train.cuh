// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace deepmd::training {

constexpr size_t kLtWorkspaceBytes = 32u << 20;

namespace lt {

using Index = std::int64_t;

struct Layout {
  Index ld, stride;
};

using MatrixBases = std::array<const void*, 4>;

struct Product {
  Index m, n, k, batch;
  Layout a, b, c, d;
  cudaDataType_t input, output;
  cublasComputeType_t compute;
  bool ta, tb, add;
  // A pointer array describes the batch, but the matrices themselves
  // determine which vector loads are legal.
  MatrixBases bases{};
  size_t workspace_bytes = kLtWorkspaceBytes;
  bool indirect() const { return bases[0] != nullptr; }
};

inline void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLASLt training contraction failed (status " +
                             std::to_string(int(status)) + ")");
  }
}

inline void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

inline Index bucket(Index size) {
  Index n = 1;
  while (n < size && n <= std::numeric_limits<Index>::max() / 4) {
    // Long ragged axes share a plan across adjacent powers of two.
    // The exact dimensions and strides are revalidated on every change.
    n *= n >= 16384 ? 4 : 2;
  }
  return n;
}

// A parameter can be a view into a ZeRO bucket at any element offset.
// cuBLASLt assumes 256-byte alignment unless the caller specifies a limit.
inline uint32_t alignment(const void* base, Index stride, cudaDataType_t type) {
  const uintptr_t bytes = type == CUDA_R_32F ? 4 : 2;
  const uintptr_t mask =
      reinterpret_cast<uintptr_t>(base) | (stride * bytes) | 16;
  return static_cast<uint32_t>(mask & -mask);
}

using Key = std::array<Index, 23>;
struct Hash {
  size_t operator()(const Key& key) const {
    size_t h = 0;
    for (auto x : key) {
      h = h * 1000003u + static_cast<size_t>(x);
    }
    return h;
  }
};

inline cublasLtMatrixLayoutOpaque_t matrix(
    cudaDataType_t dtype, Index rows, Index cols, Layout layout, int batch) {
  cublasLtMatrixLayoutOpaque_t desc;
  check(cublasLtMatrixLayoutInit(&desc, dtype, rows, cols, layout.ld));
  const auto order = CUBLASLT_ORDER_ROW;
  check(cublasLtMatrixLayoutSetAttribute(&desc, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                         &order, sizeof(order)));
  if (batch != 1) {
    check(cublasLtMatrixLayoutSetAttribute(
        &desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    check(cublasLtMatrixLayoutSetAttribute(
        &desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &layout.stride,
        sizeof(layout.stride)));
  }
  return desc;
}

struct Event {
  cudaEvent_t value;
  Event() { check(cudaEventCreate(&value)); }
  ~Event() { cudaEventDestroy(value); }
};

// Descriptors are initialized in caller-owned POD storage. No entry owns
// a CUDA handle, event, stream, allocation or pointer into a model.
struct Plan {
  using Shape = std::array<Index, 8>;
  Shape shape{};
  cublasLtMatmulDescOpaque_t operation;
  cublasLtMatrixLayoutOpaque_t a, b, c, d;
  struct Algorithm {
    cublasLtMatmulAlgo_t value;
    bool tuned;
  };
  std::optional<Algorithm> algorithm;
  bool single_choice = false;
  bool unsupported = false;

  void configure(const Product& p) {
    check(cublasLtMatmulDescInit(&operation, p.compute, CUDA_R_32F));
    const auto ta = p.ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    const auto tb = p.tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    check(cublasLtMatmulDescSetAttribute(
        &operation, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    check(cublasLtMatmulDescSetAttribute(
        &operation, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    a = matrix(p.input, p.ta ? p.k : p.m, p.ta ? p.m : p.k, p.a, p.batch);
    b = matrix(p.input, p.tb ? p.n : p.k, p.tb ? p.k : p.n, p.b, p.batch);
    c = matrix(p.output, p.m, p.n, p.c, p.batch);
    d = matrix(p.output, p.m, p.n, p.d, p.batch);
#if CUDART_VERSION >= 13000
    if (p.indirect()) {
      const uint32_t mode = CUBLASLT_BATCH_MODE_POINTER_ARRAY;
      for (auto* desc : {&a, &b, &c, &d}) {
        check(cublasLtMatrixLayoutSetAttribute(
            desc, CUBLASLT_MATRIX_LAYOUT_BATCH_MODE, &mode, sizeof(mode)));
      }
    }
#endif
  }
};

// Every trial in a shape bucket runs on the caller's stream. A single
// synchronization at the end of the first search times all candidates.
// Output storage for an accumulating operation must not modify the sum.
template <int Limit, class Execute>
bool tune(cudaStream_t stream,
          cublasLtMatmulHeuristicResult_t (&candidates)[Limit],
          int count,
          Execute execute,
          void* output,
          size_t workspace) {
  Event start[Limit], end[Limit];
  bool timed[Limit]{};
  int last = -1;
  for (int i = 0; i < count; ++i) {
    const auto& choice = candidates[i];
    if (choice.state != CUBLAS_STATUS_SUCCESS ||
        choice.workspaceSize > workspace ||
        !execute(choice.algo, output, workspace)) {
      continue;
    }
    check(cudaEventRecord(start[i].value, stream));
    int rep = 0;
    while (rep < 3 && execute(choice.algo, output, workspace)) {
      ++rep;
    }
    if (rep != 3) {
      continue;
    }
    check(cudaEventRecord(end[i].value, stream));
    timed[i] = true;
    last = i;
  }
  if (last < 0) {
    return false;
  }
  check(cudaEventSynchronize(end[last].value));
  int best = 0;
  float fastest = std::numeric_limits<float>::max();
  for (int i = 0; i <= last; ++i) {
    if (!timed[i]) {
      continue;
    }
    float elapsed;
    check(cudaEventElapsedTime(&elapsed, start[i].value, end[i].value));
    if (elapsed < fastest) {
      fastest = elapsed;
      best = i;
    }
  }
  std::swap(candidates[best], candidates[0]);
  return true;
}

// Each bucket keeps its algorithm and the most recent exact layout. A
// changing edge or node count replaces descriptors in that entry, avoiding
// an unbounded cache of ragged shapes. Revalidation is necessary only when
// a concrete extent or physical batch stride changes.
template <class Benchmark>
inline bool multiply(cublasLtHandle_t handle,
                     int device,
                     cudaStream_t stream,
                     void* workspace,
                     const Product& p,
                     const void* a,
                     const void* b,
                     const void* c,
                     void* d,
                     Benchmark benchmark,
                     bool eligible = true) {
  if (!p.m || !p.n || !p.batch) {
    return true;
  }
  if (!p.k) {
    if (!p.add || c != d) {
      throw std::invalid_argument(
          "Empty cuBLASLt reduction requires in-place accumulation");
    }
    return true;
  }
#if CUDART_VERSION < 13000
  if (p.indirect()) {
    return false;
  }
#endif
  if (p.batch > std::numeric_limits<int>::max()) {
    throw std::overflow_error("cuBLASLt batch count exceeds INT_MAX");
  }
  const auto bases =
      p.indirect() ? p.bases : MatrixBases{a, b, p.add ? c : d, d};
  const uint32_t alignments[] = {
      alignment(bases[0], p.batch > 1 ? p.a.stride : 0, p.input),
      alignment(bases[1], p.batch > 1 ? p.b.stride : 0, p.input),
      alignment(bases[2], p.batch > 1 ? p.c.stride : 0, p.output),
      alignment(bases[3], p.batch > 1 ? p.d.stride : 0, p.output)};
  const Key key{device,
                p.ta ? p.m : bucket(p.m),
                p.n,
                p.ta ? bucket(p.k) : p.k,
                bucket(p.batch),
                p.a.ld,
                p.b.ld,
                p.c.ld,
                p.d.ld,
                p.a.stride == 0,
                p.b.stride == 0,
                p.input,
                p.output,
                p.compute,
                p.ta,
                p.tb,
                p.add,
                p.indirect(),
                alignments[0],
                alignments[1],
                alignments[2],
                alignments[3],
                static_cast<Index>(p.workspace_bytes)};
  // Plans are local to each thread and Benchmark type. Mixing benchmarks
  // into a separate output, traversal uses its workspace, and long-range
  // readout disables timing. No policy times candidates during capture.
  thread_local std::unordered_map<Key, Plan, Hash> plans;
  Plan& plan = plans[key];
  const Plan::Shape shape{p.m,        p.n,        p.k,        p.batch,
                          p.a.stride, p.b.stride, p.c.stride, p.d.stride};
  const float alpha = 1.f, beta = p.add ? 1.f : 0.f;
  auto execute = [&](const cublasLtMatmulAlgo_t& algorithm, void* out,
                     size_t available) {
    // Only an unsupported algorithm permits another attempt. An execution
    // failure may already have affected an in-place accumulation.
    const auto status =
        cublasLtMatmul(handle, &plan.operation, &alpha, a, &plan.a, b, &plan.b,
                       &beta, p.add ? c : out, &plan.c, out, &plan.d,
                       &algorithm, workspace, available, stream);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED) {
      return false;
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error(
          "cuBLASLt training contraction failed (status " +
          std::to_string(int(status)) + ", m=" + std::to_string(p.m) +
          ", n=" + std::to_string(p.n) + ", k=" + std::to_string(p.k) +
          ", op=" + (p.ta ? "T" : "N") + (p.tb ? "T" : "N") +
          ", batch=" + std::to_string(p.batch) +
          (p.indirect() ? " indirect)" : " strided)"));
    }
    return true;
  };
  if (shape != plan.shape) {
    plan.configure(p);
    plan.shape = shape;
    plan.unsupported = false;
    plan.single_choice = false;
    if (plan.algorithm) {
      cublasLtMatmulHeuristicResult_t verified;
      if (cublasLtMatmulAlgoCheck(handle, &plan.operation, &plan.a, &plan.b,
                                  &plan.c, &plan.d, &plan.algorithm->value,
                                  &verified) != CUBLAS_STATUS_SUCCESS ||
          verified.workspaceSize > p.workspace_bytes) {
        plan.algorithm.reset();
      }
    }
  }
  if (plan.unsupported) {
    return false;
  }
  // A heuristic used during capture or for a small ragged batch does not
  // settle the algorithm for a later tunable shape in the same bucket.
  bool search = eligible && !plan.single_choice &&
                (!plan.algorithm || !plan.algorithm->tuned);
  if (search) {
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    search = capture == cudaStreamCaptureStatusNone;
  }
  if (!search && plan.algorithm &&
      execute(plan.algorithm->value, d, p.workspace_bytes)) {
    return true;
  }
  plan.algorithm.reset();
  cublasLtMatmulPreferenceOpaque_t pref;
  check(cublasLtMatmulPreferenceInit(&pref));
  check(cublasLtMatmulPreferenceSetAttribute(
      &pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &p.workspace_bytes,
      sizeof(p.workspace_bytes)));
  // FP16 output cannot hold an unbounded partial sum. Split-K must keep
  // its partials in the FP32 compute type until the final conversion.
  if (p.output == CUDA_R_16F && p.compute == CUBLAS_COMPUTE_32F) {
    constexpr uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    check(cublasLtMatmulPreferenceSetAttribute(
        &pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
        sizeof(reduction)));
  }
  constexpr cublasLtMatmulPreferenceAttributes_t attributes[] = {
      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
  for (int i = 0; i < 4; ++i) {
    check(cublasLtMatmulPreferenceSetAttribute(
        &pref, attributes[i], &alignments[i], sizeof(alignments[i])));
  }
  constexpr int limit = 8;
  cublasLtMatmulHeuristicResult_t candidates[limit];
  int count;
  const auto status = cublasLtMatmulAlgoGetHeuristic(
      handle, &plan.operation, &plan.a, &plan.b, &plan.c, &plan.d, &pref, limit,
      candidates, &count);
  if (p.indirect() && status == CUBLAS_STATUS_NOT_SUPPORTED) {
    plan.unsupported = true;
    return false;
  }
  check(status);
  plan.single_choice = count == 1;
  bool tuned = false;
  if (count > 1 && search) {
    benchmark([&](void* output, size_t available) {
      tuned = tune(stream, candidates, count, execute, output, available);
    });
  }
  for (int i = 0; i < count; ++i) {
    auto& choice = candidates[i];
    if (choice.state == CUBLAS_STATUS_SUCCESS &&
        execute(choice.algo, d, p.workspace_bytes)) {
      // Only the winning algorithm at the front of the list was selected
      // by timing. A later successful fallback is still a heuristic.
      plan.algorithm = Plan::Algorithm{choice.algo, tuned && i == 0};
      return true;
    }
  }
  if (p.indirect()) {
    plan.unsupported = count == 0;
    return false;
  }
  throw std::runtime_error("cuBLASLt found no training algorithm for " +
                           std::to_string(p.m) + " x " + std::to_string(p.n) +
                           " x " + std::to_string(p.k));
}

}  // namespace lt
}  // namespace deepmd::training
