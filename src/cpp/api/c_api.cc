// SPDX-License-Identifier: LGPL-3.0-or-later
#include <deepmd/c_api.h>

#include <cstring>
#include <string>

#include "api/error.h"
#include "ops/registration/operators.h"
#include "runtime/exchange/domain.h"
#include "runtime/program/binding.h"
#include "runtime/session/session.h"

#ifdef __linux__
#include <link.h>
extern "C" const ElfW(Ehdr) __ehdr_start __attribute__((visibility("hidden")));
#elif defined(__APPLE__)
#include <mach-o/getsect.h>
extern "C" const mach_header_64 __dso_handle;
#elif defined(_WIN32)
#include <windows.h>
extern "C" IMAGE_DOS_HEADER __ImageBase;
#endif

namespace {
using deepmd::checked;
using deepmd::Failure;
using deepmd::require;

#ifdef __linux__
// The SDK captures this GNU note at installation. Read the loaded image,
// including when a different library with the same SONAME was loaded first.
std::string build_id() {
  const auto* base = reinterpret_cast<const unsigned char*>(&__ehdr_start);
  const auto* segments =
      reinterpret_cast<const ElfW(Phdr)*>(base + __ehdr_start.e_phoff);
  for (size_t i = 0; i < __ehdr_start.e_phnum; ++i) {
    const auto& segment = segments[i];
    if (segment.p_type != PT_NOTE) {
      continue;
    }
    const auto* cursor = base + segment.p_vaddr;
    const auto* end = cursor + segment.p_filesz;
    while (static_cast<size_t>(end - cursor) >= sizeof(ElfW(Nhdr))) {
      const auto* note = reinterpret_cast<const ElfW(Nhdr)*>(cursor);
      const auto* name = cursor + sizeof(*note);
      const auto* data = name + ((note->n_namesz + 3) & ~3u);
      cursor = data + ((note->n_descsz + 3) & ~3u);
      if (cursor > end) {
        break;
      }
      if (note->n_type == NT_GNU_BUILD_ID && note->n_namesz == 4 &&
          std::memcmp(name, "GNU", 4) == 0 && note->n_descsz == 20) {
        constexpr char hex[] = "0123456789abcdef";
        std::string id;
        for (size_t j = 0; j < note->n_descsz; ++j) {
          id += hex[data[j] >> 4];
          id += hex[data[j] & 15];
        }
        return id;
      }
    }
  }
  throw Failure(DP_BUILD_MISMATCH, "Missing DeePMD library build ID.");
}
#else
std::string build_id() {
#ifdef __APPLE__
  unsigned long size = 0;
  const auto* data = reinterpret_cast<const char*>(
      getsectiondata(&__dso_handle, "__TEXT", "__deepmd_id", &size));
#else
  const auto module = reinterpret_cast<HMODULE>(&__ImageBase);
  const auto resource = FindResource(module, MAKEINTRESOURCE(1), RT_RCDATA);
  const auto size = resource ? SizeofResource(module, resource) : 0;
  const auto handle = resource ? LoadResource(module, resource) : nullptr;
  const auto* data =
      handle ? static_cast<const char*>(LockResource(handle)) : nullptr;
#endif
  constexpr char prefix[] = "DeePMD-ID=<";
  constexpr auto offset = sizeof(prefix) - 1;
  constexpr size_t length = 40;
  if (!data || size != offset + length + 1 || data[offset + length] != '>' ||
      std::memcmp(data, prefix, offset) != 0) {
    throw Failure(DP_BUILD_MISMATCH, "Missing DeePMD library build ID.");
  }
  return std::string(data + offset, length);
}
#endif

}  // namespace

DP_Status dp_initialize(uint32_t abi,
                        const char* expected_build,
                        DP_Error* error) {
  if (abi != DP_ABI_VERSION) {
    return DP_ABI_MISMATCH;
  }
  return checked(error, [&] {
    if (expected_build && expected_build != build_id()) {
      throw Failure(DP_BUILD_MISMATCH,
                    "The loaded DeePMD library does not match the SDK.");
    }
    deepmd::register_operators();
  });
}

DP_Status dp_open(uint32_t abi,
                  const char* path,
                  DP_Program** program,
                  DP_Error* error) {
  if (abi != DP_ABI_VERSION) {
    return DP_ABI_MISMATCH;
  }
  return checked(
      error,
      [&] {
        require(program, "Missing program destination.");
        *program = nullptr;
        require(path && *path, "Expected a deployment archive path.");
        *program = new DP_Program(path);
      },
      DP_INVALID_PROGRAM);
}

DP_Status dp_describe(const DP_Program* program,
                      DP_ProgramInfo* info,
                      DP_Error* error) {
  return checked(error, [&] {
    require(program && info, "Expected a program and information destination.");
    *info = program->info;
  });
}

DP_Status dp_single_domain(const DP_Program* program,
                           const char* candidate_id,
                           const DP_EntryInfo** domain,
                           DP_Error* error) {
  return checked(error, [&] {
    require(domain, "Missing domain entry destination.");
    *domain = nullptr;
    require(program && candidate_id, "Expected a program and candidate ID.");
    const auto& entry =
        deepmd::runtime::select_entry(program->info, candidate_id);
    require(entry.layout == DP_CANDIDATES, "Expected a candidates entry.");
    *domain = program->single_domain(entry);
  });
}

DP_Status dp_create_session(const DP_Program* program,
                            const char* entry_id,
                            DP_Device device,
                            DP_Session** session,
                            DP_Error* error) {
  return checked(error, [&] {
    require(session, "Missing session destination.");
    *session = nullptr;
    require(program && entry_id, "Expected a program and entry identifier.");
    const auto& entry =
        deepmd::runtime::select_entry(program->info, entry_id, device);
    deepmd::register_operators();
    *session = new DP_Session(*program, entry, device);
  });
}

DP_Status dp_submit(DP_Session* session,
                    const DP_Call* call,
                    DP_Result** result,
                    DP_Error* error) {
  return checked(error, [&] {
    deepmd::runtime::Exchange exchange(call ? call->partition : nullptr);
    exchange.prepare([&] {
      require(result, "Missing result destination.");
      *result = nullptr;
      require(session && call, "Expected a session and call.");
    });
    *result = session->submit(*call).release();
  });
}

DP_Status dp_get_output(const DP_Result* result,
                        const char* name,
                        DP_OutputView* output,
                        DP_Error* error) {
  return checked(error, [&] {
    require(result && name && output, "Expected a result, name and output.");
    *output = result->get_output(name);
  });
}

DP_Status dp_wait(const DP_Result* result,
                  const DP_Stream* consumer_stream,
                  DP_Error* error) {
  return checked(error, [&] {
    require(result, "Missing result to wait for.");
    result->wait(consumer_stream);
  });
}

DP_Status dp_release(DP_Result* result,
                     const DP_Stream* last_reader_stream,
                     DP_Error* error) {
  return checked(error, [&] {
    require(result, "Missing result to release.");
    DP_Result::release(result, last_reader_stream);
  });
}

DP_Status dp_destroy_session(DP_Session* session, DP_Error* error) {
  return checked(error, [&] {
    std::unique_ptr<DP_Session> owner(session);
    if (session) {
      session->close();
    }
  });
}

DP_Status dp_close(DP_Program* program, DP_Error* error) {
  return checked(error, [&] { delete program; });
}
