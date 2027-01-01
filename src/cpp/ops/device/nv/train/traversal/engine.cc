// SPDX-License-Identifier: LGPL-3.0-or-later
#include "engine.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/custom_class.h>

#include <algorithm>
#include <cstring>
#include <mutex>

#include "device/nv/math/linear/handle.h"
#include "device/nv/train/graph/batch.h"
#include "device/nv/train/traversal/memory_budget.h"
#include "registration.h"
#include "sweep_cache.h"

namespace deepmd::training {
namespace {
using PhysicalOutput =
    std::tuple<Tensor, Optional, Optional, Optional, Tensor, Tensor>;
using ValueOutput = std::tuple<Tensor, Optional, Optional, Tensor, Tensor>;

struct Request {
  const Batch& batch;
  TensorList weights, buffers;
  at::IntArrayRef config;
  at::ArrayRef<double> constants;
  Program::Builder build;
  bool save, tf32;
  enum class Outputs { Physical, Values };
  Outputs outputs = Outputs::Physical;

  Inputs inputs(at::IntArrayRef active) const;
};

Inputs Request::inputs(at::IntArrayRef active) const {
  Inputs args;
  if (!active.empty()) {
    args.first_active = std::find_if(active.begin(), active.end(),
                                     [](int64_t flag) { return flag != 0; }) -
                        active.begin();
  }
  args.weights.reserve(weights.size());
  args.buffers.reserve(buffers.size());
  args.integers = config.vec();
  args.reals = constants.vec();
  for (const auto& t : weights) {
    check_tensor(t, batch.device);
    const auto width = t.dim() ? t.size(-1) : 1;
    TORCH_CHECK(width > 0 && width <= INT_MAX,
                "Invalid width for CUDA training weight ", args.weights.size(),
                " of ", weights.size(), ". Got ", width, ".");
    args.weights.emplace_back(t.data_ptr<float>(), t.numel() / width,
                              int(width));
  }
  for (const auto& t : buffers) {
    check_tensor(t, batch.device);
    switch (t.scalar_type()) {
      case at::kFloat:
        args.buffers.push_back({t.const_data_ptr<float>(), t.numel()});
        break;
      case at::kDouble:
        args.buffers.push_back({t.const_data_ptr<double>(), t.numel()});
        break;
      case at::kBool:
        args.buffers.push_back({t.const_data_ptr<bool>(), t.numel()});
        break;
      case at::kLong:
        args.buffers.push_back({t.const_data_ptr<Index>(), t.numel()});
        break;
      default:
        TORCH_CHECK(false, "Unsupported dtype for CUDA training buffer ",
                    args.buffers.size(), " of ", buffers.size(), ". Got ",
                    t.scalar_type(), ".");
    }
  }
  return args;
}

struct Pullback {
  at::IntArrayRef active;
  const Tensor &tape, &csr;
  const Optional &output, &force, &virial, &force_mag;

  Pass pass() const {
    return force || virial || force_mag ? Pass::Pullback : Pass::Reverse;
  }
};

bool capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status;
  check_cuda(cudaStreamIsCapturing(stream, &status));
  return status != cudaStreamCaptureStatusNone;
}

// A thread keeps at most one small node table. An outstanding continuation
// owns a second reference, so a nested traversal uses its original inputs.
// Reuse on the allocation stream orders the copies after every earlier read.
Tensor node_storage(const Batch& b, cudaStream_t stream) {
  const auto bytes =
      (2 * b.n + b.frames) * sizeof(Index) + b.data[Charge].nbytes();
  constexpr size_t limit = 128u << 10;
  if (!bytes || bytes > limit || capturing(stream)) {
    return {};
  }
  thread_local Tensor storage;
  thread_local cudaStream_t owner;
  if (storage.defined() && storage.use_count() > 1) {
    return {};
  }
  if (!storage.defined() || owner != stream || storage.device() != b.device ||
      storage.nbytes() < bytes) {
    try {
      storage = b.allocate(bytes);
    } catch (const c10::OutOfMemoryError&) {
      return {};
    }
    owner = stream;
  }
  return storage;
}

// One traversal owns its working set until the physical or mixed adjoint
// is complete. Only the CSR and compact activation tape survive a forward.
class Execution {
 public:
  Execution(const Request& request, const Pullback* reverse, bool coupled)
      : stream(at::cuda::getCurrentCUDAStream(request.batch.device.index())),
        csr_(reverse ? reverse->csr
                     : at::empty({request.batch.csr_size()},
                                 request.batch.data[Type].options())),
        p(program(request, reverse, coupled)) {
    const Batch& b = request.batch;
    const Index bytes = p.tape_bytes();
    tape_ = reverse ? reverse->tape : b.allocate(request.save ? bytes : 0);
    const bool retained_tape = tape_.numel() != 0;
    // A split reduction stores one FP32 matrix per partition. A small
    // node batch supplies fewer independent reductions than a long one.
    // All contractions and tuning trials reuse this common upper budget.
    const size_t partitions = std::min<Index>(1 + b.real / 256, 16);
    run_.workspace_bytes = 128u << 10;
    for (const auto& w : request.weights) {
      while (run_.workspace_bytes < kLtWorkspaceBytes &&
             size_t(w.numel()) >
                 run_.workspace_bytes / (partitions * sizeof(float))) {
        run_.workspace_bytes *= 2;
      }
      if (run_.workspace_bytes == kLtWorkspaceBytes) {
        break;
      }
    }
    const bool suspend = p.cfg.coupled && p.physical();
    if (reverse) {
      check_tensor(tape_, b.device);
      TORCH_CHECK(tape_.scalar_type() == at::kByte && tape_.numel() == bytes,
                  "Inconsistent activation tape");
      TORCH_CHECK(
          (!reverse->force || (p.cfg.fields & Config::force)) &&
              (!reverse->virial || (p.cfg.fields & Config::virial)) &&
              (!reverse->force_mag || (p.cfg.fields & Config::force_mag)),
          "The requested cotangent has no matching physical output");
      WorkspaceArena layout;
      layout_gradients(layout, request.weights, reverse->active, nullptr);
      gradient_bytes_ = layout.peak();
      seed_ = {optional_data<double>(reverse->force, b, b.real * 3,
                                     "force cotangent"),
               optional_data<double>(reverse->virial, b, b.frame_count() * 9,
                                     "virial cotangent"),
               output_seed(reverse->output, b, {b.n, p.output->width}),
               optional_data<double>(reverse->force_mag, b, b.real * 3,
                                     "magnetic force cotangent")};
    }
    const Pass pass = p.pass;
    const bool forward = pass == Pass::Forward;
    // All offsets are known before launching any model work. Only the
    // short-lived edge operands compete with the allocator's free space.
    if (!retained_tape) {
      temporary_ = b.allocate(bytes);
    }
    WorkspaceArena saved(
        retained_tape ? tape_.data_ptr() : temporary_.data_ptr(), bytes);
    // Only the forward consumes raw endpoints and the unsorted mask.
    auto construct = [&](void* scratch) {
      return build_csr({b.n, b.e, csr_.data_ptr<Index>()},
                       b.data[Endpoints].const_data_ptr<Index>(),
                       b.data[Mask].const_data_ptr<bool>(), scratch, stream);
    };
    const Index sort = forward ? construct(nullptr) : 0;
    const Index limit =
        at::cuda::getCurrentDeviceProperties()->totalGlobalMem / 32;
    auto prepare = [&](bool retain) {
      WorkspaceArena scratch, sweep;
      if (p.cfg.precision == Precision::FP16 && !p.value_only()) {
        scale_ = scratch.take<Exponents>(1);
      }
      header(suspend ? sweep : scratch);
      saved.rewind(0);
      p.retain_edges(retain);
      p.allocate(scratch, saved, limit, sweep.peak());
      const auto& offsets = p.workspace_offsets();
      const size_t workspace = suspend ? offsets.size() - 2 : 0;
      // The CSR sort shares one block with the sweep, not the entire arena.
      const Index shared = offsets[workspace + 1] - offsets[workspace];
      const Index extra = std::max<Index>(0, sort - shared);
      if (retain && !can_retain(b.device.index(), scratch.peak() + extra)) {
        return false;
      }
      std::vector<char*> bases;
      for (size_t i = 1; i < offsets.size(); ++i) {
        const Index bytes = offsets[i] - offsets[i - 1];
        scratch_.push_back(
            b.allocate(bytes + (i - 1 == workspace ? extra : 0)));
        bases.push_back(reinterpret_cast<char*>(scratch_.back().data_ptr()));
      }
      // Gradients survive the sweep. Allocating them last lets the allocator
      // release the tape and scratch together during optimizer capture.
      std::vector<float*> gradients;
      if (reverse && !suspend) {
        gradients = allocate_gradients(b, request.weights, reverse->active);
      }
      p.bind(bases, gradients);
      WorkspaceArena stable(bases[0], offsets[1]);
      if (scale_) {
        scale_ = stable.take<Exponents>(1);
      }
      if (suspend) {
        sweep_bytes_ = offsets.back() - offsets[workspace];
        WorkspaceArena local(bases[workspace], sweep_bytes_);
        header(local);
      } else {
        header(stable);
      }
      return true;
    };
    bool retained_edges = false;
    if (p.physical() && pass != Pass::Reverse && !capturing(stream)) {
      try {
        retained_edges = prepare(true);
      } catch (const c10::OutOfMemoryError&) {
        // Allocator fragmentation or a process limit can invalidate the
        // free-space estimate before any model work has been submitted.
        scratch_.clear();
      }
    }
    if (!retained_edges) {
      prepare(false);
    }
    run_.pass = pass;
    run_.stream = stream;
    // In FP16 mode the seed and radial maps need the full FP32 mantissa.
    // Their shared rounding error enters every term of the virial trace.
    run_.tf32 = request.tf32 && p.cfg.precision != Precision::FP16;
    run_.device = b.device.index();
    run_.handle = current_lt_handle();
    if (forward) {
      construct((suspend ? scratch_.back() : scratch_.front()).data_ptr());
    }
    if (!p.value_only()) {
      p.clear_adjoint(stream);
    }
    seed_.scale = scale_;
    seed_.explicit_geometry = p.cfg.coupled;
    initialize(p, b.data[Vector].const_data_ptr<double>(), seed_,
               b.frame_count(), stream);
    // A coupled traversal exports its features before the consumer supplies
    // their cotangents. Only an uncoupled traversal can defer evaluation
    // and submit both sweeps together.
    if (retained_edges) {
      cache_key_ = sweep_key(request, reverse);
    }
    defer_evaluation_ = retained_edges && !suspend;
    if (!defer_evaluation_) {
      submit([&](Run run) { p.evaluate(run); });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (suspend) {
      scratch_.pop_back();
    }
  }

  bool backward() const { return p.pass != Pass::Forward; }

  void resume(const Batch& b, TensorList weights, at::IntArrayRef active) {
    // A continuation can return on a different host thread. The stream
    // stays fixed, but the cuBLASLt handle belongs to the calling thread.
    run_.handle = current_lt_handle();
    if (cache_key_ && capturing(stream)) {
      cache_key_.reset();
    }
    scratch_.push_back(b.allocate(sweep_bytes_));
    WorkspaceArena arena(scratch_.back().data_ptr(), sweep_bytes_);
    header(arena);
    p.resume(arena, active.empty() ? std::vector<float*>{}
                                   : allocate_gradients(b, weights, active));
  }

  std::pair<Tensor, Optional> features(const Batch& b) const {
    const FeatureRows rows(p, 0, b.real);
    auto read = [&](const FeatureRows::Plane& plane) {
      if (p.pass == Pass::Forward) {
        return matrix(plane.value, b.real, plane.width);
      }
      auto output = at::empty({b.real, plane.width}, b.data[Weight].options());
      plane.tangent(output.data_ptr<float>(), scale_, stream);
      return output;
    };
    auto descriptor = read(rows.descriptor);
    Optional l1;
    if (rows.l1.width) {
      l1 = read(rows.l1).view({b.real, 3, rows.l1.width / 3});
    }
    return {descriptor, l1};
  }

  ValueOutput values(const Batch& b, bool export_descriptor) {
    TORCH_CHECK(p.value_only(), "Expected a value-only forward traversal");
    Optional descriptor, l1;
    if (export_descriptor) {
      std::tie(descriptor, l1) = features(b);
    }
    return {matrix(p.output->v, b.n, p.output->width), descriptor, l1, tape_,
            saved_csr(b)};
  }

  std::pair<Optional, Optional> tangents(const Batch& b) const {
    if (p.pass == Pass::Reverse) {
      return {};
    }
    return features(b);
  }

  PhysicalOutput physical(const Batch& b,
                          const Optional& descriptor,
                          const Optional& l1) {
    TORCH_CHECK(p.pass == Pass::Forward && p.physical(),
                "Expected a physical forward traversal");
    reverse(b, descriptor, l1);
    const auto& vector = b.data[Vector];
    Optional force, virial, force_mag;
    if (p.cfg.fields & Config::force) {
      force = at::empty({b.real, 3}, vector.options());
    }
    if (p.cfg.fields & Config::virial) {
      virial = at::zeros({b.frame_count(), 9}, vector.options());
    }
    if (p.cfg.fields & Config::force_mag) {
      force_mag = at::empty({b.real, 3}, vector.options());
    }
    scatter(p, vector.const_data_ptr<double>(),
            {force ? force->data_ptr<double>() : nullptr,
             virial ? virial->data_ptr<double>() : nullptr,
             force_mag ? force_mag->data_ptr<double>() : nullptr, scale_},
            stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {matrix(p.output->v, b.n, p.output->width),
            force,
            virial,
            force_mag,
            tape_,
            saved_csr(b)};
  }

  std::vector<Tensor> pullback(const Batch& b,
                               const Optional& descriptor,
                               const Optional& l1) {
    TORCH_CHECK(p.pass != Pass::Forward, "Expected a parameter traversal");
    reverse(b, descriptor, l1);
    if (scale_ && slab_.numel()) {
      restore_gradients(slab_.data_ptr<float>(), slab_.numel(), scale_, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::move(result_);
  }

  const cudaStream_t stream;

 private:
  Tensor csr_, nodes_;
  Program p;
  Tensor tape_, temporary_, slab_;
  std::vector<Tensor> scratch_, result_;
  Run run_{};
  Seeds seed_{};
  Exponents* scale_ = nullptr;
  Index sweep_bytes_ = 0;
  Index gradient_bytes_ = 0;
  std::optional<SweepCache::Key> cache_key_;
  bool defer_evaluation_ = false;

  Program program(const Request& request,
                  const Pullback* reverse,
                  bool coupled) {
    const auto& batch = request.batch;
    TORCH_CHECK(!reverse || reverse->active.size() == request.weights.size(),
                "Invalid CUDA training gradient mask");
    auto args = request.inputs(reverse ? reverse->active : at::IntArrayRef{});
    const auto pass = reverse ? reverse->pass() : Pass::Forward;
    const auto config = args.read_config(coupled, pass);
    TORCH_CHECK(
        bool(config.fields) == (request.outputs == Request::Outputs::Physical),
        "Physical output flags do not match the CUDA training operator");
    TORCH_CHECK(
        !(config.state || config.electronic) || batch.data[Charge].numel(),
        "Electronic conditioning requires one charge and multiplicity per "
        "frame");
    const int major = at::cuda::getCurrentDeviceProperties()->major;
    TORCH_CHECK(
        config.precision != Precision::BF16 || major >= 8,
        "CUDA BF16 training requires CUDA compute capability 8.0 or higher");
    TORCH_CHECK(
        config.precision != Precision::FP16 || major >= 7,
        "CUDA FP16 training requires CUDA compute capability 7.0 or higher");
    return Program(graph(batch, config, pass), std::move(args), pass,
                   request.build, config);
  }

  Graph graph(const Batch& b, const Config& config, Pass pass) {
    auto g = b.graph(csr_);
    if (!config.coupled || !config.fields || pass == Pass::Reverse) {
      return g;
    }
    nodes_ = node_storage(b, stream);
    if (!nodes_.defined()) {
      return g;
    }
    // The small frame and type tensors can change addresses every step.
    // Stage their current values before either sweep. The two Index arrays
    // and the frame counts precede the optional FP32 conditioning values.
    auto* next = static_cast<char*>(nodes_.data_ptr());
    auto copy = [&](auto* source, Input field) {
      const auto bytes = b.data[field].nbytes();
      if (!bytes) {
        return source;
      }
      auto* dest = next;
      next += bytes;
      check_cuda(cudaMemcpyAsync(dest, source, bytes, cudaMemcpyDeviceToDevice,
                                 stream));
      return reinterpret_cast<decltype(source)>(dest);
    };
    g.type = copy(g.type, Type);
    g.frame = copy(g.frame, Frame);
    g.global = copy(g.global, Count);
    g.charge = copy(g.charge, Charge);
    return g;
  }

  template <class T>
  static Index address(T* ptr) {
    return reinterpret_cast<Index>(ptr);
  }

  // Each submission site has its own pair of forward and pullback caches.
  // The suspended traversal releases its final block, so the resumed
  // sweep must use the current header and gradient slab addresses.
  template <class Emit>
  void submit(Emit emit) {
    if (!cache_key_) {
      emit(run_);
      return;
    }
    auto& key = cache_key_->layout;
    const auto prefix = key.size();
    key.insert(key.end(), {address(run_.workspace), address(run_.scratch),
                           address(run_.operands),
                           slab_.defined() ? address(slab_.data_ptr()) : 0});
    thread_local SweepCache sweeps[2];
    sweeps[backward()].run(*cache_key_, stream, [&](cudaStream_t target) {
      Run run = run_;
      run.stream = target;
      emit(run);
    });
    key.resize(prefix);
  }

  // The key is a lossless encoding, including dynamic tiling dimensions,
  // cotangent presence, parameter masks and the exact bits of host scalars.
  // Identical addresses can hold new values on every optimizer step.
  SweepCache::Key sweep_key(const Request& request,
                            const Pullback* pullback) const {
    SweepCache::Key result{run_.device, {}};
    auto& key = result.layout;
    key.reserve(128 + request.config.size() + request.constants.size() +
                7 * (request.weights.size() + request.buffers.size()));
    key.insert(key.end(), {address(stream), address(request.build),
                           static_cast<Index>(p.pass), run_.tf32, request.save,
                           Index(run_.workspace_bytes), address(scale_),
                           p.cfg.coupled, sweep_bytes_, gradient_bytes_});
    auto tensor = [&](const Tensor& t) {
      if (!t.defined()) {
        key.push_back(-1);
        return;
      }
      key.push_back(t.dim());
      key.push_back(static_cast<Index>(t.scalar_type()));
      key.push_back(address(t.const_data_ptr()));
      key.insert(key.end(), t.sizes().begin(), t.sizes().end());
    };
    tensor(csr_);
    tensor(tape_);
    tensor(temporary_);
    auto batch = request.batch.data;
    if (p.cfg.coupled) {
      const auto& g = p.graph;
      key.insert(key.end(),
                 {g.nodes, g.edges, g.frames, g.real, address(g.type),
                  address(g.frame), address(g.global), address(g.charge)});
      batch = {};
    }
    const auto stable = scratch_.size() - p.cfg.coupled;
    for (auto list : {batch, request.weights, request.buffers,
                      TensorList(scratch_.data(), stable)}) {
      key.push_back(list.size());
      for (const auto& t : list) {
        tensor(t);
      }
    }
    key.push_back(request.config.size());
    key.insert(key.end(), request.config.begin(), request.config.end());
    key.push_back(request.constants.size());
    for (double value : request.constants) {
      Index bits;
      std::memcpy(&bits, &value, sizeof(value));
      key.push_back(bits);
    }
    if (pullback) {
      if (!p.cfg.coupled) {
        for (auto seed : {&pullback->output, &pullback->force,
                          &pullback->virial, &pullback->force_mag}) {
          tensor(seed->value_or(Tensor{}));
        }
      }
      key.insert(key.end(), pullback->active.begin(), pullback->active.end());
    }
    return result;
  }

  // Outputs alias their immutable tape planes. Without a retained tape a
  // compact result prevents a read-only consumer from pinning the workspace.
  Tensor matrix(const float* value, Index rows, int width) const {
    const auto& saved = tape_.numel() ? tape_ : temporary_;
    if (!rows) {
      return at::empty({0, width}, saved.options().dtype(at::kFloat));
    }
    const Index start = reinterpret_cast<const char*>(value) -
                        static_cast<const char*>(saved.data_ptr());
    auto result = saved.narrow(0, start, rows * width * sizeof(float))
                      .view(at::kFloat)
                      .view({rows, width});
    return tape_.numel() ? result : result.clone();
  }

  Tensor saved_csr(const Batch& b) const {
    return tape_.numel() ? csr_ : at::empty({0}, b.data[Type].options());
  }

  static const float* output_seed(const Optional& tensor,
                                  const Batch& b,
                                  at::IntArrayRef shape) {
    if (!tensor) {
      return nullptr;
    }
    TORCH_CHECK(tensor->sizes() == shape,
                "Expected a CUDA training cotangent of shape ", shape, ", got ",
                tensor->sizes());
    check_tensor(*tensor, b.device);
    return tensor->const_data_ptr<float>();
  }

  void reverse(const Batch& b, const Optional& descriptor, const Optional& l1) {
    TORCH_CHECK(!l1 || p.l1,
                "An l=1 cotangent requires Cartesian node features");
    const auto* scalar =
        descriptor ? output_seed(descriptor, b, {b.real, p.descriptor->width})
                   : nullptr;
    const auto* vector =
        l1 ? output_seed(l1, b, {b.real, 3, p.l1->width / 3}) : nullptr;
    const auto* weight = b.data[Weight].const_data_ptr<float>();
    // Coupled cotangents are supplied after suspension. Like the geometry
    // seeds in initialize(), they enter the graph through the current
    // device fields, without recording the caller's transient pointers.
    auto seed = [&](cudaStream_t target) {
      seed_output(p, weight, seed_, scalar, vector, target);
    };
    if (!defer_evaluation_) {
      seed(stream);
    }
    submit([&](Run run) {
      if (defer_evaluation_) {
        p.evaluate(run);
        seed(run.stream);
      }
      p.reverse(run);
    });
  }

  void layout_gradients(WorkspaceArena& storage,
                        TensorList weights,
                        at::IntArrayRef active,
                        std::vector<float*>* gradients) {
    for (size_t i = 0; i < weights.size(); ++i) {
      if (!active[i]) {
        continue;
      }
      const Index count = weights[i].numel();
      const Index offset = storage.mark() / sizeof(float);
      auto* data = storage.take<float>(count);
      if (gradients) {
        (*gradients)[i] = data;
        result_.push_back(
            slab_.narrow(0, offset, count).view(weights[i].sizes()));
      }
    }
  }

  std::vector<float*> allocate_gradients(const Batch& b,
                                         TensorList weights,
                                         at::IntArrayRef active) {
    // All parameter gradients share a stream-owned allocation. Aligned
    // slices preserve the contraction layouts and require one zero fill.
    slab_ = at::zeros({gradient_bytes_ / Index(sizeof(float))},
                      b.data[Weight].options());
    std::vector<float*> gradients(weights.size());
    WorkspaceArena storage(slab_.data_ptr(), gradient_bytes_);
    layout_gradients(storage, weights, active, &gradients);
    return gradients;
  }

  void header(WorkspaceArena& arena) {
    run_.workspace = arena.take<char>(run_.workspace_bytes);
    run_.operands = arena.take<float>((p.operand_size() + 1) / 2);
    run_.scratch = arena.take<float>(p.scratch_size());
  }

  bool can_retain(int device, Index needed) const {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    using runtime::GraphMemoryBudget;
    // The gradient slab is still outstanding. The remaining margin covers
    // rounding to an allocation class and concurrent streams.
    const auto fits = [&](Index available) {
      return (available - gradient_bytes_) * 8 / 10 >= needed;
    };
    return fits(GraphMemoryBudget::reusable_bytes(stats)) ||
           fits(GraphMemoryBudget(device, stats).available);
  }
};

// The independently differentiated long-range graph runs between the two
// sweeps. A continuation owns every tensor referenced by the suspended
// program and releases the scratch allocation as soon as the sweep ends.
class Coupling : public torch::CustomClassHolder {
 public:
  Coupling(const Request& request, const Pullback* reverse)
      : graph_(request.batch.data.vec()),
        weights_(request.weights.vec()),
        buffers_(request.buffers.vec()),
        execution_(std::in_place, request, reverse, true) {
    if (reverse) {
      active_ = reverse->active.vec();
      output_ = reverse->output;
    }
  }

  // The creating operator reads these before publishing the continuation.
  auto features(const Batch& b) const { return execution_->features(b); }
  auto tangents(const Batch& b) const { return execution_->tangents(b); }

  PhysicalOutput physical(const Optional& descriptor, const Optional& l1) {
    return resume(&Execution::physical, descriptor, l1);
  }

  std::vector<Tensor> pullback(const Optional& descriptor, const Optional& l1) {
    return resume(&Execution::pullback, descriptor, l1);
  }

 private:
  std::mutex mutex_;
  std::vector<Tensor> graph_, weights_, buffers_;
  Optional output_;
  std::vector<Index> active_;
  std::optional<Execution> execution_;

  template <class Output>
  Output resume(Output (Execution::*finish)(const Batch&,
                                            const Optional&,
                                            const Optional&),
                const Optional& descriptor,
                const Optional& l1) {
    const std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(execution_,
                "A CUDA training continuation is consumable only once");
    const Batch b(graph_, execution_->backward() ? Saved : Size);
    const c10::cuda::CUDAGuard guard(b.device);
    TORCH_CHECK(
        at::cuda::getCurrentCUDAStream(b.device.index()).stream() ==
            execution_->stream,
        "A CUDA training continuation must resume on its original stream");
    const auto release = c10::make_scope_exit([&] {
      execution_.reset();
      graph_.clear();
      weights_.clear();
      buffers_.clear();
      output_.reset();
      active_.clear();
    });
    execution_->resume(b, weights_, active_);
    return ((*execution_).*finish)(b, descriptor, l1);
  }
};

template <bool Coupled>
struct ForwardOp {
  Program::Builder build;

  auto operator()(TensorList data,
                  TensorList weights,
                  TensorList buffers,
                  at::IntArrayRef config,
                  at::ArrayRef<double> constants,
                  bool save,
                  bool tf32) const {
    const Batch b(data);
    const c10::cuda::CUDAGuard guard(b.device);
    const Request request{b,         weights, buffers, config,
                          constants, build,   save,    tf32};
    if constexpr (Coupled) {
      auto session = c10::make_intrusive<Coupling>(request, nullptr);
      auto [descriptor, l1] = session->features(b);
      return std::make_tuple(descriptor, l1, session);
    } else {
      return Execution(request, nullptr, false).physical(b, {}, {});
    }
  }
};

template <bool Coupled>
struct BackwardOp {
  Program::Builder build;

  auto operator()(TensorList data,
                  TensorList weights,
                  TensorList buffers,
                  at::IntArrayRef config,
                  at::ArrayRef<double> constants,
                  bool tf32,
                  at::IntArrayRef active,
                  const Tensor& tape,
                  const Tensor& csr,
                  const Optional& atom,
                  const Optional& force,
                  const Optional& virial,
                  const Optional& force_mag) const {
    const Batch b(data, Saved);
    const c10::cuda::CUDAGuard guard(b.device);
    const Request request{b,         weights, buffers, config,
                          constants, build,   true,    tf32};
    const Pullback reverse{active, tape, csr, atom, force, virial, force_mag};
    if constexpr (Coupled) {
      auto session = c10::make_intrusive<Coupling>(request, &reverse);
      auto [descriptor, l1] = session->tangents(b);
      return std::make_tuple(descriptor, l1, session);
    } else {
      return Execution(request, &reverse, false).pullback(b, {}, {});
    }
  }
};

struct ValueForward {
  Program::Builder build;

  ValueOutput operator()(TensorList data,
                         TensorList weights,
                         TensorList buffers,
                         at::IntArrayRef config,
                         at::ArrayRef<double> constants,
                         bool save,
                         bool tf32,
                         bool export_descriptor) const {
    const Batch b(data);
    const c10::cuda::CUDAGuard guard(b.device);
    const Request request{b,      weights,   buffers,
                          config, constants, build,
                          save,   tf32,      Request::Outputs::Values};
    return Execution(request, nullptr, export_descriptor)
        .values(b, export_descriptor);
  }
};

struct ValueBackward {
  Program::Builder build;

  std::vector<Tensor> operator()(TensorList data,
                                 TensorList weights,
                                 TensorList buffers,
                                 at::IntArrayRef config,
                                 at::ArrayRef<double> constants,
                                 bool tf32,
                                 at::IntArrayRef active,
                                 const Tensor& tape,
                                 const Tensor& csr,
                                 const Optional& output,
                                 const Optional& descriptor,
                                 const Optional& l1,
                                 bool coupled) const {
    TORCH_CHECK(coupled || (!descriptor && !l1),
                "Feature cotangents require a coupled CUDA traversal");
    const Batch b(data, Saved);
    const c10::cuda::CUDAGuard guard(b.device);
    const Request request{b,      weights,   buffers,
                          config, constants, build,
                          true,   tf32,      Request::Outputs::Values};
    const Pullback reverse{active, tape, csr, output, {}, {}, {}};
    return Execution(request, &reverse, coupled).pullback(b, descriptor, l1);
  }
};

}  // namespace

void register_model(torch::Library& library, Program::Builder build) {
  static auto coupling = torch::class_<Coupling>("deepmd_train", "Coupling")
                             .def("physical", &Coupling::physical)
                             .def("pullback", &Coupling::pullback);
  library.def("value_fwd", torch::dispatch(c10::kCUDA, ValueForward{build}));
  library.def("value_bwd", torch::dispatch(c10::kCUDA, ValueBackward{build}));
  library.def("energy_force_fwd",
              torch::dispatch(c10::kCUDA, ForwardOp<false>{build}));
  library.def("energy_force_bwd",
              torch::dispatch(c10::kCUDA, BackwardOp<false>{build}));
  library.def("coupled_fwd",
              torch::dispatch(c10::kCUDA, ForwardOp<true>{build}));
  library.def("coupled_bwd",
              torch::dispatch(c10::kCUDA, BackwardOp<true>{build}));
}

}  // namespace deepmd::training
