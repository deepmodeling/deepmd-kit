// SPDX-License-Identifier: LGPL-3.0-or-later
#include "program.cuh"

#include <limits>

namespace deepmd::training {

int Inputs::integer() {
  const auto x = next(integers, int_index, "integer");
  if (x < std::numeric_limits<int>::min() ||
      x > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Invalid CUDA training integer at index " +
                                std::to_string(int_index - 1));
  }
  return static_cast<int>(x);
}

float Inputs::real() { return next(reals, real_index, "real"); }

Config Inputs::read_config(bool coupled, Pass pass) {
  // Layout supplies the common fields before any model-specific attributes.
  Config cfg{};
  cfg.ntypes = integer();
  cfg.blocks = integer();
  const auto precision = integer();
  require(precision >= 0 && precision <= int(Precision::FP16),
          "Invalid CUDA training precision");
  cfg.precision = static_cast<Precision>(precision);
  cfg.state = integer();
  cfg.electronic = integer();
  cfg.head = static_cast<Head>(integer());
  cfg.fields = integer();
  const auto vectors = integer();
  require(vectors == 0 || (vectors == 1 && coupled),
          "Cartesian l=1 features require a coupled CUDA traversal");
  cfg.requires_l1 = vectors;
  cfg.coupled = coupled;
  cfg.rcut = real();
  cfg.eps = real();
  require(cfg.blocks > 0 && cfg.ntypes > 0 && cfg.rcut > 0 &&
              cfg.head >= Head::Energy && cfg.head <= Head::Descriptor &&
              (cfg.fields &
               ~(Config::force | Config::virial | Config::force_mag)) == 0 &&
              (!(coupled || cfg.fields) || cfg.head == Head::Energy) &&
              (cfg.fields || pass != Pass::Pullback),
          "Invalid CUDA training configuration");
  return cfg;
}

// Residuals and views share the loss cotangent of their base field.
static void retain_adjoint(Var field) {
  while (field->base) {
    field = field->base;
  }
  field->crosses_stage = true;
}

Program::Program(
    Graph g, Inputs inputs, Pass traversal, Builder build, Config config)
    : graph(g), pass(traversal), cfg(config), inputs_(std::move(inputs)) {
  stages_.reserve(3 * cfg.blocks + 2);
  {
    auto scope = coordinates();
    edge = temp(g.edges, 3);
  }
  build(*this);
  require(!(cfg.fields & Config::force_mag) || moment,
          "Magnetic forces require a magnetic graph");
  require(output && output->rows == g.nodes && !output->packed() &&
              (cfg.head != Head::Energy || output->width == 1) &&
              (cfg.head != Head::Descriptor || output == descriptor) &&
              output->storage == Storage::Node,
          "Invalid CUDA training output");
  if (!bindings_.empty()) {
    stage();
  }
  // The terminal field can also be the direct output of an earlier stage.
  retain_adjoint(output);
  require(bool(l1) == cfg.requires_l1,
          "Inconsistent CUDA training l=1 feature selection");
  if (cfg.coupled) {
    require(descriptor && (!l1 || (l1 != descriptor && l1->width % 3 == 0)),
            "Invalid long-range feature layout");
    // Both feature cotangents precede the fitting-stage pullback and
    // survive the stage-local zero fills, including during replay.
    for (auto* field : {descriptor, l1}) {
      if (field) {
        auto& slot = *field;
        require(slot.storage == Storage::Node && slot.rows == g.nodes &&
                    !slot.packed() && slot.needs_clear() && !slot.base &&
                    !slot.replacement && field != output,
                "Long-range coupling requires additive FP32 node features");
        slot.crosses_stage = true;
      }
    }
  }
  for (const auto& v : slots_) {
    if (v.operand_count >= 0) {
      const auto gradient =
          packed_size(v.size(), value_only() || v.packed_grad());
      operands_ = std::max(operands_, v.operand_count + gradient);
    }
  }
  auto finish = [](const char* name, size_t read, size_t size) {
    if (read != size) {
      throw std::invalid_argument(std::string("Unused CUDA training ") + name +
                                  " at index " + std::to_string(read) +
                                  ", received " + std::to_string(size));
    }
  };
  finish("integer", inputs_.int_index, inputs_.integers.size());
  finish("real", inputs_.real_index, inputs_.reals.size());
  finish("buffer", buffer_index_, inputs_.buffers.size());
  finish("weight", weight_index_, inputs_.weights.size());
}

// Only quantities handed to another stage need a persistent loss adjoint.
// Internal FFN and interaction adjoints reuse the stage's edge storage.
void Program::stage(std::initializer_list<Var> outputs) {
  for (auto* slot : outputs) {
    if (slot) {
      retain_adjoint(slot);
    }
  }
  // The stage boundary resolves the storage class of every output,
  // including projections selected as anchors by their consumer.
  const auto begin = stages_.empty() ? 0 : stages_.back().end;
  auto& plan = stages_.emplace_back();
  plan.begin = begin;
  plan.end = slots_.size();
  const bool dual = pass == Pass::Pullback;
  const bool primal = pass == Pass::Forward;
  plan.evaluation.reserve(bindings_.size());
  if (!value_only()) {
    plan.adjoint.reserve(bindings_.size());
  }
  for (const auto& op : bindings_) {
    const auto& x = *op.output;
    const bool transient = x.storage == Storage::Temporary;
    const bool restore =
        !value_only() && transient && x.stage_adjoint() != Adjoint::OutputOnly;
    const bool evaluate = primal || (dual && x.storage != Storage::Parameter);
    auto emit = [&](Pass direction) {
      Launch call = op.call;
      call.pass = direction;
      if (evaluate) {
        plan.evaluation.push_back(call);
      }
      if (restore) {
        plan.restore.push_back(call);
      }
    };
    // A transient matrix needs two products for value and tangent.
    // A nonlinear dual kernel writes both with one traversal.
    if (!dual || (transient && op.matrix)) {
      emit(Pass::Forward);
    }
    if (dual) {
      emit(Pass::Tangent);
    }
    if (primal ? physical() && x.storage != Storage::Parameter : !x.geometric) {
      Launch reverse = op.call;
      reverse.pass = dual ? Pass::Pullback : Pass::Reverse;
      plan.adjoint.push_back(reverse);
    }
  }
  std::reverse(plan.adjoint.begin(), plan.adjoint.end());
  bindings_.clear();
}

void Program::start_fitting(Var features) {
  descriptor = features;
  // The fitting reads a retained node field. A frozen descriptor still
  // supplies the coordinate tangent, but has no parameter adjoint.
  if (pass != Pass::Forward && weight_index_ <= inputs_.first_active) {
    if (!bindings_.empty()) {
      stage({features});
    }
    for (auto& stage : stages_) {
      stage.restore.clear();
      stage.adjoint.clear();
    }
  }
}

void Program::operands(Var result, Index count) {
  result->operand_count = count;
}

Var Program::weight() {
  return &Inputs::next(inputs_.weights, weight_index_, "weight");
}

Var Program::make(Index rows, int width, Storage storage) {
  require(width > 0 && rows >= 0 &&
              rows <= std::numeric_limits<Index>::max() / width,
          "Invalid CUDA tensor extent");
  auto& slot = slots_.emplace_back();
  slot.rows = rows;
  slot.width = width;
  slot.storage = storage;
  slot.has_tangent =
      storage != Storage::Constant && storage != Storage::Parameter;
  slot.geometric = coordinates_ > 0;
  return &slot;
}

Var Program::node(Index rows, int width) {
  return make(rows, width, Storage::Node);
}
Var Program::temp(Index rows, int width) {
  return make(rows, width,
              parameters_ ? Storage::Parameter : Storage::Temporary);
}
Var Program::compact_values(Var x) {
  x->full_adjoint = true;
  return compact(x);
}

Var Program::compact(Var x) {
  x->precision = cfg.precision;
  return x;
}

// A projected residual shares the loss cotangent with its input. The
// coordinate adjoints remain distinct on the tape because both values
// enter the mixed weight contraction.
Var Program::residual(Var x) {
  require(x->storage == Storage::Node,
          "An angular residual requires a retained node field");
  Var y = node(x->rows, x->width);
  y->base = x;
  y->precision = x->precision;
  y->full_adjoint = x->full_adjoint;
  return y;
}

// A full first write removes the need for a zero fill. A later
// contraction can still add another contribution to the same field.
Var Program::overwrite(Var x) {
  x->assigned = true;
  return x;
}

// A destructive transform keeps its result on the tape. The producer
// receives a local primal adjoint reconstructed by the transform's VJP.
Var Program::inplace(Var x) {
  auto& slot = *x;
  require(slot.storage == Storage::Node && !slot.base && !slot.replacement,
          "An in-place projection requires an independent node field");
  Var y = node(x->rows, x->width);
  y->precision = x->precision;
  y->full_adjoint = x->full_adjoint;
  slot.replacement = y;
  slot.reconstruct = true;
  return y;
}

Var Program::exclusive(Var x) {
  x->exclusive = true;
  return x;
}

Var Program::anchor(Var x) {
  x->storage = Storage::Anchor;
  return compact(x);
}
Var Program::output_only(Var x) {
  x->adjoint = Adjoint::OutputOnly;
  return x;
}

// A unique reverse consumer reads each primal and tangent before
// replacing them with the corresponding cotangents. Unlike a forward-only
// output, this field must be restored during activation replay.
Var Program::consume(Var x) {
  require(x->storage == Storage::Temporary && !x->full_adjoint,
          "An in-place adjoint requires an equal-width temporary");
  x->adjoint = Adjoint::LastUse;
  return exclusive(x);
}

Var Program::result(Index rows, int width) {
  return (depth_ || parameters_) ? temp(rows, width) : node(rows, width);
}

Var Program::matrix_result(Var x, Var w, Index rows, int width) {
  return (x->has_tangent || w->has_tangent)
             ? result(rows, width)
             : make(rows, width, Storage::Parameter);
}

Var Program::constant(const float* ptr, Index rows, int width) {
  auto x = make(rows, width, Storage::Constant);
  x->v = const_cast<float*>(ptr);
  return x;
}

Var Program::view(Var x, Index rows, int width, Index offset) {
  auto* y = make(rows, width, Storage::View);
  y->base = x;
  y->offset = offset;
  y->parameter = x->parameter;
  y->has_tangent = x->has_tangent;
  y->precision = x->precision;
  y->full_adjoint = x->full_adjoint;
  return y;
}

Var Program::reshape(Var x, Index rows, int width) {
  Var y = view(x, rows, width, 0);
  require(x->size() == y->size(), "Inconsistent CUDA tensor reshape");
  return y;
}

// A row interval aliases its parameter and the corresponding gradient
// slice. The optimizer still owns a single contiguous matrix.
Var Program::weight_rows(Var w, Index first, Index rows) {
  require(w->parameter && !w->packed() && first >= 0 && rows > 0 &&
              rows <= w->rows - first,
          "Invalid CUDA parameter row interval");
  return view(w, rows, w->width, first * w->width);
}

namespace {
float* allocate_field(WorkspaceArena& arena,
                      const Field& v,
                      bool gradient = false) {
  const auto size = v.size();
  const bool packed = gradient ? v.packed_grad() : v.packed();
  return arena.take<float>(packed ? size / 2 + size % 2 : size);
}
}  // namespace

Index Program::tape_bytes() {
  WorkspaceArena arena;
  layout_tape(arena);
  return arena.peak();
}

// Sizing assigns virtual addresses. Binding replaces them in the same order.
// Converted weights precede all activations. Only the final interval requires
// a zero fill before the physical reverse sweep.
void Program::layout_tape(WorkspaceArena& tape) {
  for (const auto& w : weights_) {
    w.converted->v =
        reinterpret_cast<float*>(tape.take<uint16_t>(w.converted->size()));
  }
  for (auto& v : slots_) {
    if (v.replacement) {
      continue;
    }
    if (v.storage == Storage::Node || v.storage == Storage::Anchor ||
        v.storage == Storage::Parameter) {
      v.v = allocate_field(tape, v);
    }
    if (physical() && v.storage == Storage::Node && !v.needs_clear()) {
      v.g = allocate_field(tape, v, true);
    }
  }
  const auto start = tape.mark();
  node_gradients_.start = tape.take(0);
  if (physical()) {
    for (auto& v : slots_) {
      if (v.storage == Storage::Node && !v.replacement && v.needs_clear()) {
        v.g = allocate_field(tape, v, true);
      }
    }
  }
  node_gradients_.count = (tape.mark() - start) / sizeof(float);
}

// Node primals and first adjoints survive the autograd boundary. Edge
// temporaries span one stage, except for the geometry shared by all blocks.
void Program::allocate(WorkspaceArena& work,
                       WorkspaceArena& tape,
                       Index block_size,
                       Index sweep_bytes) {
  layout_tape(tape);
  // Stable fields can use multiple backing blocks. A zero-fill interval
  // and a shared stage suffix must each remain physically contiguous.
  offsets_ = {0};
  auto split = [&] {
    if (work.mark() >= work.peak() &&
        work.mark() - offsets_.back() >= block_size) {
      offsets_.push_back(work.mark());
    }
  };
  const bool dual = pass == Pass::Pullback;
  const bool ordinary = pass == Pass::Reverse;
  if (dual) {
    for (auto& v : slots_) {
      if (v.storage == Storage::Node && !v.replacement) {
        v.d = allocate_field(work, v);
        split();
      }
    }
  }
  if (pass != Pass::Forward) {
    const auto start = work.mark();
    node_gradients_.start = work.take(0);
    for (auto& v : slots_) {
      if ((v.storage == Storage::Node || v.storage == Storage::Parameter) &&
          !v.replacement && v.crosses_stage && !v.base) {
        (dual ? v.h : v.g) = allocate_field(work, v, true);
      }
    }
    node_gradients_.count = (work.mark() - start) / sizeof(float);
  }
  // The same receiver moment and first projection feed both sweeps of
  // the pullback. Their tangents survive until the stage adjoint.
  if (dual) {
    for (auto& v : slots_) {
      if (v.storage == Storage::Anchor) {
        v.d = allocate_field(work, v);
        split();
      }
    }
  }
  const Index edge_start = work.mark();
  edge_gradients_.start = work.take(0);
  for (auto& v : slots_) {
    if (!value_only() &&
        (v.storage == Storage::Temporary || v.storage == Storage::Anchor) &&
        v.crosses_stage && (!v.geometric || pass == Pass::Forward)) {
      v.g = allocate_field(work, v, true);
      if (dual) {
        v.h = allocate_field(work, v, true);
      }
    }
  }
  edge_gradients_.count = (work.mark() - edge_start) / sizeof(float);
  split();
  // A transient shared by stages needs its value and tangent until the
  // final consumer. In an ordinary reverse, restore the producer before
  // traversing its consumers in reverse. Its internal activations then
  // remain available for its own adjoint.
  for (auto& stage : stages_) {
    // Frozen stages supply tangents without revisiting their edge activations.
    stage.retained =
        (retain_edges_ && !stage.adjoint.empty()) || &stage == &stages_.front();
    if (ordinary && !stage.retained) {
      for (size_t j = stage.begin; j < stage.end; ++j) {
        const auto& v = slots_[j];
        if (v.storage == Storage::Temporary && v.crosses_stage) {
          stage.retained = true;
          break;
        }
      }
    }
    // A stage's local adjoints are live only after its successors have
    // retired. Their space can hold the next stage's saved activations.
    for (size_t j = stage.begin; j < stage.end; ++j) {
      auto& v = slots_[j];
      if (v.storage == Storage::Temporary &&
          v.stage_adjoint() != Adjoint::OutputOnly &&
          (stage.retained || v.crosses_stage)) {
        v.v = allocate_field(work, v);
        if (dual) {
          v.d = allocate_field(work, v);
        }
      }
    }
    split();
    if (!sweep_bytes) {
      allocate_local(stage, work);
    }
  }
  // A long-range region separates the sweeps. Its allocator can reuse all
  // stage-local storage and GEMM scratch without moving any live field.
  if (sweep_bytes) {
    if (work.mark() > offsets_.back()) {
      offsets_.push_back(work.mark());
    }
    work.take<char>(sweep_bytes);
    for (auto& stage : stages_) {
      allocate_local(stage, work);
    }
  }
  if (work.peak() > offsets_.back()) {
    offsets_.push_back(work.peak());
  }
}

void Program::allocate_local(Stage& stage, WorkspaceArena& work) {
  auto scope = work.scope();
  const bool dual = pass == Pass::Pullback;
  const bool ordinary = pass == Pass::Reverse;
  for (size_t j = stage.begin; j < stage.end; ++j) {
    auto& v = slots_[j];
    if (v.storage == Storage::Temporary &&
        (v.stage_adjoint() == Adjoint::OutputOnly ||
         (!stage.retained && !v.crosses_stage))) {
      v.v = allocate_field(work, v);
      if (dual) {
        v.d = allocate_field(work, v);
      }
    }
  }
  if (value_only()) {
    return;
  }
  // Full matrix writes use beta=0 and need no prior memset. All other
  // cotangents share one contiguous zero-fill interval in the stage.
  auto allocate_adjoint = [&](Slot& v) {
    if (v.replacement) {
      v.g = allocate_field(work, v, true);
    } else if (v.storage == Storage::Temporary ||
               v.storage == Storage::Anchor) {
      v.reconstruct = true;
      if (v.geometric && pass != Pass::Forward) {
        v.g = v.h = nullptr;
      } else if (v.stage_adjoint() != Adjoint::Separate) {
        v.g = v.v;
        v.h = v.d;
      } else if (!v.crosses_stage) {
        v.g = allocate_field(work, v, true);
        if (dual) {
          v.h = allocate_field(work, v, true);
        }
      }
    } else if ((v.storage == Storage::Parameter ||
                v.storage == Storage::Node) &&
               !v.base && !v.crosses_stage) {
      if (dual) {
        v.h = allocate_field(work, v, true);
      }
      if (ordinary) {
        v.g = allocate_field(work, v, true);
      }
    }
  };
  for (size_t j = stage.begin; j < stage.end; ++j) {
    if (!slots_[j].needs_clear()) {
      allocate_adjoint(slots_[j]);
    }
  }
  auto clear = work.mark();
  stage.gradients.start = work.take(0);
  for (size_t j = stage.begin; j < stage.end; ++j) {
    if (slots_[j].needs_clear()) {
      allocate_adjoint(slots_[j]);
    }
  }
  stage.gradients.count = (work.mark() - clear) / sizeof(float);
}

void Program::Region::clear(cudaStream_t stream) const {
  if (count) {
    check_cuda(cudaMemsetAsync(start, 0, count * sizeof(float), stream));
  }
}
void Program::clear_adjoint(cudaStream_t stream) {
  node_gradients_.clear(stream);
  edge_gradients_.clear(stream);
}

// The scratch planner assigns virtual offsets. Binding applies the base
// address once and resolves aliases after their backing fields are live.
void Program::bind(const std::vector<char*>& storage,
                   const std::vector<float*>& gradients) {
  WorkspaceArena layout;
  const auto base = reinterpret_cast<uintptr_t>(layout.take(0));
  auto rebase = [&](float*& ptr) {
    if (ptr) {
      const Index position = reinterpret_cast<uintptr_t>(ptr) - base;
      const auto next =
          std::upper_bound(offsets_.begin() + 1, offsets_.end() - 1, position);
      const auto block = next - offsets_.begin() - 1;
      ptr = reinterpret_cast<float*>(storage[block] +
                                     (position - offsets_[block]));
    }
  };
  if (pass != Pass::Forward) {
    rebase(node_gradients_.start);
  }
  rebase(edge_gradients_.start);
  for (auto& stage : stages_) {
    rebase(stage.gradients.start);
  }
  for (auto& v : slots_) {
    if (v.base) {
      if (v.storage != Storage::View && pass != Pass::Reverse) {
        rebase(v.d);
      }
      continue;
    }
    if (v.storage == Storage::Temporary) {
      rebase(v.v);
    }
    if (v.storage != Storage::Node || pass == Pass::Reverse || v.replacement) {
      rebase(v.g);
    }
    rebase(v.d);
    rebase(v.h);
  }
  bind_aliases(gradients);
}

void Program::resume(WorkspaceArena& sweep,
                     const std::vector<float*>& gradients) {
  for (auto& stage : stages_) {
    allocate_local(stage, sweep);
  }
  bind_aliases(gradients);
}

void Program::bind_aliases(const std::vector<float*>& gradients) {
  for (size_t i = 0; i < gradients.size(); ++i) {
    if (pass == Pass::Pullback) {
      inputs_.weights[i].h = gradients[i];
    } else {
      inputs_.weights[i].g = gradients[i];
    }
  }
  // Replacement chains point to later fields. Resolve them from the
  // final storage owner before binding views in producer order.
  for (auto it = slots_.rbegin(); it != slots_.rend(); ++it) {
    if (it->replacement) {
      it->v = it->replacement->v;
      it->d = it->replacement->d;
      it->h = it->replacement->h;
    }
  }
  for (auto& v : slots_) {
    if (v.base) {
      // The two allocation passes can place an alias before its owner.
      // Binding follows data dependencies, including chained residuals.
      if (v.storage == Storage::View) {
        auto address = [&](float* ptr) {
          return ptr ? ptr + v.offset : nullptr;
        };
        v.v = address(v.base->v);
        v.d = address(v.base->d);
        v.g = address(v.base->g);
        v.h = address(v.base->h);
        v.reconstruct = v.base->reconstruct;
      } else if (pass == Pass::Reverse) {
        v.g = v.base->g;
      } else {
        v.h = v.base->h;
      }
    }
  }
}

void Program::launch(const std::vector<Launch>& kernels, Run run) {
  for (const auto& kernel : kernels) {
    kernel(run);
  }
}

void Program::evaluate(Run run) {
  pack_weights(run);
  for (const auto& stage : stages_) {
    if (pass != Pass::Reverse) {
      launch(stage.evaluation, run);
    } else if (stage.retained) {
      launch(stage.restore, run);
    }
  }
}

void Program::reverse(Run run) {
  for (auto it = stages_.rbegin(); it != stages_.rend(); ++it) {
    if (it->adjoint.empty()) {
      continue;
    }
    if (!it->retained) {
      launch(it->restore, run);
    }
    it->gradients.clear(run.stream);
    launch(it->adjoint, run);
  }
}

}  // namespace deepmd::training
