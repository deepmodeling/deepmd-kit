// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/exchange/domain.h"

#include <ATen/ops/cat.h>
#include <torch/library.h>

#include "runtime/storage/views.h"

namespace deepmd::runtime {
namespace {

// AOTInductor invokes external operators on the submitting thread. Bind
// only the current invocation, including its current ownership and stream.
thread_local Exchange* current = nullptr;

template <Operation Kind>
void exchange(const c10::OperatorHandle& op,
              c10::DispatchKeySet keys,
              torch::jit::Stack* stack) {
  if (!current) {
    // A Python evaluator may share this dispatcher with a native client.
    op.redispatchBoxed(keys.remove(c10::DispatchKey::BackendSelect), stack);
    return;
  }
  at::Tensor owned;
  if constexpr (Kind == Operation::AddSources) {
    owned = stack->back().toTensor();
    stack->pop_back();
  }
  auto& rows = stack->back();
  rows = current->exchange(Kind, rows.toTensor(), owned);
}

// Sources travel in rank order. The interaction sees its own rows first
// and the remaining ranks in order. The transpose swaps the blocks back.
at::Tensor swap_prefix(const at::Tensor& rows, int64_t first, int64_t second) {
  if (!first || !second) {
    return rows.contiguous();
  }
  return at::cat({rows.narrow(0, first, second), rows.narrow(0, 0, first),
                  rows.slice(0, first + second)});
}

}  // namespace

void register_domain_operators() {
  static const auto operators = [] {
    torch::Library ops(torch::Library::FRAGMENT, "deepmd_domain", std::nullopt,
                       __FILE__, __LINE__);
    auto bind = [&](const std::string& name, torch::CppFunction kernel) {
      const auto qualified = "deepmd_domain::" + name;
      const auto args = name == "add_sources" ? "(Tensor rows, Tensor owned)"
                                              : "(Tensor rows)";
      auto schema = torch::schema((qualified + args + " -> Tensor").c_str());
      auto op = c10::Dispatcher::singleton().findSchema({qualified, ""});
      if (op) {
        require(op->schema() == schema && !op->hasKernelForDispatchKey(
                                              c10::DispatchKey::BackendSelect),
                "Conflicting domain operator registration.");
      } else {
        ops.def(std::move(schema));
      }
      ops.impl(name.c_str(), c10::DispatchKey::BackendSelect,
               std::move(kernel));
    };
    using torch::CppFunction;
    bind("read_rows",
         CppFunction::makeFromBoxedFunction<&exchange<Operation::ReadRows>>());
    bind("add_to_owners", CppFunction::makeFromBoxedFunction<
                              &exchange<Operation::AddToOwners>>());
    bind("frame_sum",
         CppFunction::makeFromBoxedFunction<&exchange<Operation::FrameSum>>());
    bind("read_sources", CppFunction::makeFromBoxedFunction<
                             &exchange<Operation::ReadSources>>());
    bind(
        "add_sources",
        CppFunction::makeFromBoxedFunction<&exchange<Operation::AddSources>>());
    return ops;
  }();
}

void Exchange::agree(DP_Status local) const {
  // AOTInductor converts exceptions crossing its C interface to a generic
  // runner error. Preserve the collective verdict and never vote twice.
  if (interrupted_) {
    std::rethrow_exception(interrupted_);
  }
  DP_Status group = DP_RUNTIME_ERROR;
  if (domain_->agree(domain_->context, local, &group) != DP_OK) {
    throw Failure(DP_RUNTIME_ERROR, "Domain agreement failed.");
  }
  if (group != local) {
    if (group == DP_OK) {
      throw Failure(DP_RUNTIME_ERROR, "Group accepted a rejected domain.");
    }
    throw Failure(group, "Another domain rejected the call.");
  }
}

void Exchange::send(Transfer& transfer) const {
  const auto source = view(transfer.source, transfer.dtype);
  DP_Buffer target{transfer.destination.mutable_data_ptr(),
                   view(transfer.destination, transfer.dtype).layout};
  if (transfer.transport(domain_->context, &source, &target, stream_) !=
      DP_OK) {
    throw Failure(DP_RUNTIME_ERROR, "Domain transfer failed.");
  }
}

void Exchange::finish(std::vector<Transfer>& transfers) const {
  if (domain_) {
    agree(DP_OK);
    for (auto& transfer : transfers) {
      send(transfer);
    }
  }
}

Exchange::Scope::Scope(Exchange& exchange, int64_t slots) : previous_(current) {
  exchange.slots_ = slots;
  current = exchange.domain_ ? &exchange : nullptr;
}

Exchange::Scope::~Scope() { current = previous_; }

void Exchange::source_layout(const at::Tensor& rows) {
  // A new invocation can have different ownership at the same local size.
  // All ranks, including empty domains, contribute to the source offsets.
  auto share = rows.new_zeros({domain_->size}, at::kLong);
  share.select(0, domain_->rank).fill_(domain_->owned_count);
  auto counts = exchange(Operation::FrameSum, share).cpu();
  const auto* sizes = counts.const_data_ptr<int64_t>();
  source_count_ = 0;
  for (int rank = 0; rank < domain_->size; ++rank) {
    require(sizes[rank] >= 0 && sizes[rank] <= INT64_MAX - source_count_,
            "Invalid domain source count.");
    if (rank == domain_->rank) {
      require(sizes[rank] == domain_->owned_count,
              "Source counts disagree with local ownership.");
      source_begin_ = source_count_;
    }
    source_count_ += sizes[rank];
  }
}

Transfer Exchange::packet(Operation op,
                          const at::Tensor& value,
                          const at::Tensor& reference,
                          at::Tensor& result) const {
  require(stream_
              ? value.is_cuda() && value.get_device() == stream_->device.index
              : value.is_cpu(),
          "Expected an exchange packet on the session device.");
  const auto scalar = value.scalar_type();
  require(scalar == at::kFloat || scalar == at::kDouble ||
              (op == Operation::FrameSum && scalar == at::kLong),
          "Invalid domain exchange element type.");
  const auto type = scalar == at::kLong     ? DP_INT64
                    : scalar == at::kDouble ? DP_FLOAT64
                                            : DP_FLOAT32;
  const auto owned = domain_->owned_count;
  if (op == Operation::FrameSum) {
    require(domain_->frame_sum, "Missing frame sum callback.");
    result = value.new_empty(value.sizes());
    return {domain_->frame_sum, type, value.contiguous(), result};
  }
  require(value.dim() == 2 && value.size(1) > 0,
          "Expected a domain feature matrix.");
  if (op == Operation::ReadSources || op == Operation::AddSources) {
    require(source_count_ >= 0, "Missing source layout.");
    const auto width = value.size(1);
    auto whole = value.new_empty({source_count_, width});
    auto local = whole.narrow(0, source_begin_, owned);
    if (op == Operation::ReadSources) {
      require(value.size(0) == owned, "Expected one source per owned atom.");
      auto share = whole.new_zeros(whole.sizes());
      share.narrow(0, source_begin_, owned).copy_(value);
      result = whole;
      return {domain_->frame_sum, type, std::move(share), whole};
    }
    require(value.size(0) == source_count_ &&
                reference.sizes() == at::IntArrayRef{owned, width} &&
                reference.scalar_type() == scalar &&
                reference.device() == value.device(),
            "Source response disagrees with the owned packet.");
    result = local;
    return {domain_->frame_sum, type, swap_prefix(value, owned, source_begin_),
            whole};
  }
  const bool transpose = op == Operation::AddToOwners;
  const auto transport =
      transpose ? domain_->add_to_owners : domain_->read_rows;
  require(transport, transpose ? "Missing feature accumulation callback."
                               : "Missing feature read callback.");
  require(value.size(0) == slots_, "Expected one feature row per atom slot.");
  result = value.new_empty(value.sizes());
  auto owners = result.narrow(0, 0, owned);
  owners.copy_(value.narrow(0, 0, owned));
  auto copies = result.narrow(0, owned, slots_ - owned);
  if (!transpose) {
    return {transport, type, owners, copies};
  }
  copies.zero_();
  return {transport, type, value.narrow(0, owned, slots_ - owned).contiguous(),
          owners};
}

at::Tensor Exchange::exchange(Operation op,
                              const at::Tensor& rows,
                              const at::Tensor& owned) {
  if (op == Operation::ReadSources && source_count_ < 0) {
    source_layout(rows);
  }
  at::Tensor result;
  try {
    auto transfer = prepare([&] { return packet(op, rows, owned, result); });
    agree(DP_OK);
    send(transfer);
  } catch (...) {
    interrupted_ = std::current_exception();
    throw;
  }
  return op == Operation::ReadSources
             ? swap_prefix(result, source_begin_, domain_->owned_count)
             : result;
}

}  // namespace deepmd::runtime
