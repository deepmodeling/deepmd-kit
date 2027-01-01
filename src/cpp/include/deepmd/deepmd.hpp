// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <deepmd/c_api.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace deepmd {

class Error : public std::runtime_error {
 public:
  Error(DP_Status status, const char* message)
      : std::runtime_error(message), status(status) {}
  const DP_Status status;
};

namespace detail {

template <typename Operation, typename... Args>
void check(Operation operation, Args... args) {
  char message[1024];
  DP_Error error{message, sizeof(message), 0, 0};
  const auto status = operation(args..., &error);
  if (status != DP_OK) {
    throw Error(status, status == DP_ABI_MISMATCH ? "Incompatible DeePMD ABI."
                                                  : message);
  }
}

struct Close {
  void operator()(DP_Program* p) const noexcept { dp_close(p, nullptr); }
  void operator()(DP_Session* s) const noexcept {
    dp_destroy_session(s, nullptr);
  }
};

struct Release {
  mutable std::optional<DP_Stream> reader;

  void operator()(DP_Result* result) const noexcept {
    dp_release(result, reader ? &*reader : nullptr, nullptr);
  }
};

}  // namespace detail

class Program {
 public:
  explicit Program(const std::string& path) {
    DP_Program* program;
    detail::check(dp_open, DP_ABI_VERSION, path.c_str(), &program);
    program_.reset(program);
    detail::check(dp_describe, program, &info_);
  }

  const DP_ProgramInfo& describe() const {
    if (!program_) {
      throw Error(DP_INVALID_ARGUMENT, "The program has been moved.");
    }
    return info_;
  }

  /** Borrow the preferred single-domain entry, or nullptr if absent. */
  const DP_EntryInfo* single_domain(const char* candidate_id) const {
    const DP_EntryInfo* domain;
    detail::check(dp_single_domain, program_.get(), candidate_id, &domain);
    return domain;
  }

 private:
  friend class Session;
  std::unique_ptr<DP_Program, detail::Close> program_;
  DP_ProgramInfo info_{};
};

class Result {
 public:
  /** A host wait only completes production. For automatic release, keep
   * the last consumer stream alive and join all readers onto that stream
   * before destruction. Serialize stream waits on this result. */
  void wait(const DP_Stream* consumer_stream = nullptr) const {
    detail::check(dp_wait, result_.get(), consumer_stream);
    if (consumer_stream) {
      result_.get_deleter().reader = *consumer_stream;
    }
  }

  /** Return a borrowed view. The result must outlive its final reader. */
  DP_OutputView get_output(const char* name) const {
    DP_OutputView view;
    detail::check(dp_get_output, result_.get(), name, &view);
    return view;
  }

  /** Explicit release reports errors. Omit the stream only when all reads
   * have completed. An invalid stream leaves the result with the caller. */
  void release(const DP_Stream* last_reader_stream = nullptr) {
    char message[1024];
    DP_Error error{message, sizeof(message), 0, 0};
    const auto status = dp_release(result_.get(), last_reader_stream, &error);
    if (status != DP_INVALID_ARGUMENT) {
      result_.release();
    }
    if (status != DP_OK) {
      throw Error(status, message);
    }
  }

 private:
  friend class Session;
  explicit Result(DP_Result* result) : result_(result) {}
  std::unique_ptr<DP_Result, detail::Release> result_;
};

class Session {
 public:
  Session(const Program& program, const char* entry_id, DP_Device device) {
    detail::check(dp_initialize, DP_ABI_VERSION, DP_BUILD_ID);
    DP_Session* session;
    detail::check(dp_create_session, program.program_.get(), entry_id, device,
                  &session);
    session_.reset(session);
  }

  Result submit(const DP_Call& call) {
    DP_Result* result;
    detail::check(dp_submit, session_.get(), &call, &result);
    return Result(result);
  }

  /** Wait on the host for production. Use submit for asynchronous reads. */
  Result evaluate(const DP_Call& call) {
    auto result = submit(call);
    result.wait();
    return result;
  }

  void close() { detail::check(dp_destroy_session, session_.release()); }

 private:
  std::unique_ptr<DP_Session, detail::Close> session_;
};

}  // namespace deepmd
