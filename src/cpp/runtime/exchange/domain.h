// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <ATen/core/Tensor.h>

#include <exception>
#include <vector>

#include "runtime/validation/error.h"

namespace deepmd::runtime {

void register_domain_operators();

enum class Operation {
  ReadRows,
  AddToOwners,
  FrameSum,
  ReadSources,
  AddSources
};

struct Transfer {
  using Transport = decltype(DP_Partition::add_to_owners);
  Transport transport;
  int32_t dtype;
  at::Tensor source;
  at::Tensor destination;
};

// Every local failure must reach the same vote as the next transfer on
// its peers. A failed collective cannot be retried or followed by a vote.
class Exchange {
 public:
  explicit Exchange(const DP_Partition* domain,
                    const DP_Stream* stream = nullptr)
      : domain_(domain), stream_(stream) {}

  template <class Prepare>
  auto prepare(Prepare prepare) const {
    if (!domain_) {
      return prepare();
    }
    require(domain_->agree, "A spatial domain requires an agreement callback.");
    try {
      return prepare();
    } catch (const Failure& failure) {
      agree(failure.status);
      throw;
    } catch (const std::bad_alloc&) {
      agree(DP_OUT_OF_MEMORY);
      throw;
    } catch (...) {
      agree(DP_RUNTIME_ERROR);
      throw;
    }
  }

  class Scope {
   public:
    Scope(Exchange& exchange, int64_t slots);
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope();

   private:
    Exchange* previous_;
  };

  at::Tensor exchange(Operation op,
                      const at::Tensor& rows,
                      const at::Tensor& owned = {});
  void finish(std::vector<Transfer>& transfers) const;

 private:
  void agree(DP_Status local) const;
  void send(Transfer& transfer) const;
  void source_layout(const at::Tensor& rows);
  Transfer packet(Operation op,
                  const at::Tensor& rows,
                  const at::Tensor& owned,
                  at::Tensor& result) const;

  const DP_Partition* domain_;
  const DP_Stream* stream_;
  int64_t slots_ = 0;
  int64_t source_begin_ = 0;
  int64_t source_count_ = -1;
  std::exception_ptr interrupted_;
};

inline at::Tensor row_matrix(const at::Tensor& value) {
  // The entry has one frame. Fold only the component axes into the packet.
  auto rows = value.squeeze(0);
  return rows.dim() == 1 ? rows.unsqueeze(1) : rows.flatten(1);
}

inline void schedule(std::vector<Transfer>& transfers,
                     const DP_Partition& domain,
                     int32_t operation,
                     int32_t dtype,
                     at::Tensor& value) {
  if (operation == DP_ADD_TO_OWNERS) {
    require(domain.add_to_owners, "Missing endpoint accumulation callback.");
    const auto owned = domain.owned_count;
    auto owners = value.narrow(1, 0, owned).clone(at::MemoryFormat::Contiguous);
    auto copies = value.narrow(1, owned, value.size(1) - owned).contiguous();
    transfers.push_back(
        {domain.add_to_owners, dtype, row_matrix(copies), row_matrix(owners)});
    value = std::move(owners);
  } else if (operation == DP_FRAME_SUM) {
    require(domain.frame_sum, "Missing frame sum callback.");
    auto whole = value.new_empty(value.sizes());
    transfers.push_back({domain.frame_sum, dtype, value.contiguous(), whole});
    value = std::move(whole);
  }
}

}  // namespace deepmd::runtime
