// SPDX-License-Identifier: LGPL-3.0-or-later
#include "runtime/exchange/domain.h"

#include <c10/util/ScopeExit.h>
#include <torch/library.h>

#include "runtime/session/session.h"
#include "runtime/storage/views.h"

namespace deepmd::runtime {
namespace {

// AOTInductor invokes external operators on the submitting thread. Bind
// only the current invocation, including its current ownership and stream.
thread_local Exchange* current = nullptr;

template <bool Transpose>
void exchange_rows(const c10::OperatorHandle& op,
                   c10::DispatchKeySet keys,
                   torch::jit::Stack* stack) {
  if (!current) {
    // A Python evaluator may share this dispatcher with a native client.
    op.redispatchBoxed(keys.remove(c10::DispatchKey::BackendSelect), stack);
    return;
  }
  auto& rows = stack->back();
  rows = current->rows(rows.toTensor(), Transpose);
}

}  // namespace

void register_domain_operators() {
  static const auto operators = [] {
    torch::Library ops(torch::Library::FRAGMENT, "deepmd_domain", std::nullopt,
                       __FILE__, __LINE__);
    for (const std::string name : {"read_rows", "add_to_owners"}) {
      const auto qualified = "deepmd_domain::" + name;
      auto schema =
          torch::schema((qualified + "(Tensor rows) -> Tensor").c_str());
      auto op = c10::Dispatcher::singleton().findSchema({qualified, ""});
      if (op) {
        require(op->schema() == schema && !op->hasKernelForDispatchKey(
                                              c10::DispatchKey::BackendSelect),
                "Conflicting domain operator registration.");
      } else {
        ops.def(std::move(schema));
      }
    }
    using torch::CppFunction;
    ops.impl("read_rows", c10::DispatchKey::BackendSelect,
             CppFunction::makeFromBoxedFunction<&exchange_rows<false>>());
    ops.impl("add_to_owners", c10::DispatchKey::BackendSelect,
             CppFunction::makeFromBoxedFunction<&exchange_rows<true>>());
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

std::vector<at::Tensor> Exchange::run(const DP_Session& session,
                                      const std::vector<at::Tensor>& inputs) {
  void* stream = stream_ ? stream_->handle : nullptr;
  if (!domain_) {
    return session.run(inputs, stream);
  }
  slots_ = inputs.front().size(1);
  auto* previous = std::exchange(current, this);
  auto reset = c10::make_scope_exit([previous] { current = previous; });
  return session.run(inputs, stream);
}

Transfer Exchange::feature_transfer(const at::Tensor& value,
                                    bool transpose,
                                    at::Tensor& result) const {
  const auto transport =
      transpose ? domain_->add_to_owners : domain_->read_rows;
  require(transport, transpose ? "Missing feature accumulation callback."
                               : "Missing feature read callback.");
  require(value.dim() == 2 && value.size(0) == slots_ && value.size(1) > 0 &&
              (value.scalar_type() == at::kFloat ||
               value.scalar_type() == at::kDouble) &&
              (stream_ ? value.is_cuda() &&
                             value.get_device() == stream_->device.index
                       : value.is_cpu()),
          "Expected a floating-point feature matrix on the session device.");
  const auto owned = domain_->owned_count;
  result = value.new_empty(value.sizes());
  auto owners = result.narrow(0, 0, owned);
  owners.copy_(value.narrow(0, 0, owned));
  auto copies = result.narrow(0, owned, slots_ - owned);
  const auto type =
      value.scalar_type() == at::kDouble ? DP_FLOAT64 : DP_FLOAT32;
  if (!transpose) {
    return {transport, type, owners, copies};
  }
  copies.zero_();
  return {transport, type, value.narrow(0, owned, slots_ - owned).contiguous(),
          owners};
}

at::Tensor Exchange::rows(const at::Tensor& value, bool transpose) {
  at::Tensor result;
  try {
    auto transfer =
        prepare([&] { return feature_transfer(value, transpose, result); });
    agree(DP_OK);
    send(transfer);
  } catch (...) {
    interrupted_ = std::current_exception();
    throw;
  }
  return result;
}

}  // namespace deepmd::runtime
