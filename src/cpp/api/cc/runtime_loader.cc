// SPDX-License-Identifier: LGPL-3.0-or-later
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <vector>

#include "Runtime.h"
#include "common.h"
#include "version.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#if defined(__linux__)
#include <link.h>
#endif
#endif

namespace {

std::string path_separator() {
#if defined(_WIN32)
  return ";";
#else
  return ":";
#endif
}

std::vector<std::string> split_paths(const std::string& paths) {
  std::vector<std::string> result;
  const std::string sep = path_separator();
  std::string::size_type begin = 0;
  while (begin <= paths.size()) {
    const std::string::size_type end = paths.find(sep, begin);
    std::string item = paths.substr(
        begin, end == std::string::npos ? std::string::npos : end - begin);
    if (!item.empty()) {
      result.push_back(item);
    }
    if (end == std::string::npos) {
      break;
    }
    begin = end + sep.size();
  }
  return result;
}

std::string dirname_of(const std::string& path) {
  const std::string::size_type pos = path.find_last_of("/\\");
  if (pos == std::string::npos) {
    return "";
  }
  return path.substr(0, pos + 1);
}

std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty()) {
    return name;
  }
  const char last = dir[dir.size() - 1];
  if (last == '/' || last == '\\') {
    return dir + name;
  }
#if defined(_WIN32)
  return dir + "\\" + name;
#else
  return dir + "/" + name;
#endif
}

std::string library_directory(const void* address) {
#if defined(_WIN32)
  HMODULE module = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(address), &module)) {
    return "";
  }
  char path[MAX_PATH];
  const DWORD size = GetModuleFileNameA(module, path, MAX_PATH);
  if (size == 0 || size == MAX_PATH) {
    return "";
  }
  return dirname_of(std::string(path, size));
#else
  Dl_info info;
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) {
    return "";
  }
  return dirname_of(info.dli_fname);
#endif
}

const std::string& sdk_directory() {
  static const auto directory =
      library_directory(reinterpret_cast<const void*>(&library_directory));
  return directory;
}

void* open_library(const std::string& path, std::string& error) {
#if defined(_WIN32)
  HMODULE handle = LoadLibraryA(path.c_str());
  if (handle == nullptr) {
    const DWORD code = GetLastError();
    error = "LoadLibrary failed with Windows error " + std::to_string(code);
  }
  return reinterpret_cast<void*>(handle);
#else
  dlerror();
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* dl_error = dlerror();
    error = dl_error == nullptr ? "dlopen failed" : dl_error;
  }
  return handle;
#endif
}

constexpr char kOperatorLibrary[] = DEEPMD_OPERATOR_LIBRARY;

#if defined(__linux__)
int loaded_module(dl_phdr_info* info, size_t, void* data) {
  const char* slash = std::strrchr(info->dlpi_name, '/');
  return std::strcmp(slash ? slash + 1 : info->dlpi_name,
                     static_cast<const std::string*>(data)->c_str()) == 0;
}

bool reuse_pt_operator(std::string name, const std::string& path) {
  // Absolute paths bypass SONAME matching and can register the same PyTorch
  // schemas twice. If name lookup fails, match a module without a SONAME
  // by basename. Its presence alone cannot establish build compatibility.
  void* handle = dlopen(name.c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (handle == nullptr && !dl_iterate_phdr(loaded_module, &name)) {
    return false;
  }
  if (handle != nullptr) {
    const auto same_build = reinterpret_cast<int (*)(const char*)>(
        dlsym(handle, "deepmd_pt_same_build"));
    // A bare library name cannot identify an on-disk installation to compare
    // build IDs against; refuse to reuse an unverified operator library.
    const bool compatible =
        same_build && path != name && same_build(path.c_str());
    dlclose(handle);
    if (compatible) {
      return true;
    }
  }
  throw deepmd::deepmd_exception(
      "Cannot verify that the loaded PyTorch operators match " + path +
      ". Use the SDK and Python package from the same build.");
}
#endif

void load_operator(const std::string& path) {
  std::string error;
  if (open_library(path, error) == nullptr) {
    throw deepmd::deepmd_exception("Failed to load operator library " + path +
                                   ": " + error);
  }
}

void load_operators(const deepmd::Runtime& runtime) {
  // A separate runtime prefix may supply only the execution library.
  // Prefer its operators, then the SDK's, then the build-tree search path.
  std::string path = join_path(library_directory(&runtime), kOperatorLibrary);
  if (!std::ifstream(path)) {
    path = join_path(sdk_directory(), kOperatorLibrary);
    if (!std::ifstream(path)) {
      path = kOperatorLibrary;
    }
  }
#if defined(__linux__)
  if (!reuse_pt_operator(kOperatorLibrary, path)) {
    load_operator(path);
  }
#else
  load_operator(path);
#endif
  if (const char* custom = std::getenv("DP_PLUGIN_PATH")) {
    for (const auto& file : split_paths(custom)) {
      std::cerr << "Loading customized plugin defined in DP_PLUGIN_PATH: "
                << file << std::endl;
      load_operator(file);
    }
  }
}

void close_library(void* handle) {
  if (handle == nullptr) {
    return;
  }
#if defined(_WIN32)
  FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
  dlclose(handle);
#endif
}

const deepmd::Runtime* load_runtime() {
  constexpr const char* entry_name = "deepmd_model_runtime_v1";
  const std::string name = DEEPMD_RUNTIME_LIBRARY;
  std::vector<std::string> candidates;
  if (const char* paths = std::getenv("DP_BACKEND_PLUGIN_PATH")) {
    for (const auto& dir : split_paths(paths)) {
      candidates.push_back(join_path(dir, name));
    }
  }
  if (!sdk_directory().empty()) {
    candidates.push_back(join_path(sdk_directory(), name));
  }
  candidates.push_back(name);

  std::ostringstream errors;
  for (const auto& path : candidates) {
    std::string error;
    void* handle = open_library(path, error);
    if (!handle) {
      errors << "\n  " << path << ": " << error;
      continue;
    }
#if defined(_WIN32)
    const auto entry = reinterpret_cast<decltype(&deepmd_model_runtime_v1)>(
        GetProcAddress(reinterpret_cast<HMODULE>(handle), entry_name));
#else
    const auto entry = reinterpret_cast<decltype(&deepmd_model_runtime_v1)>(
        dlsym(handle, entry_name));
#endif
    if (entry) {
      if (const auto* runtime = entry(deepmd::kRuntimeCxxAbi)) {
        // Models and registered operators retain code in the runtime for
        // the life of the process. Only rejected libraries are unloaded.
        return runtime;
      }
      errors << "\n  " << path << ": incompatible C++ ABI";
    } else {
      errors << "\n  " << path << ": missing " << entry_name;
    }
    close_library(handle);
  }
  throw deepmd::deepmd_exception("Unable to load " + name +
                                 ". Install it next to libdeepmd_cc or set "
                                 "DP_BACKEND_PLUGIN_PATH. Tried:" +
                                 errors.str());
}

const deepmd::Runtime& loaded_runtime() {
  static const auto* instance = load_runtime();
  return *instance;
}

int thread_count(const char* name, std::ostream* warnings) {
  const char* value = std::getenv(name);
  if (!value) {
    return 0;
  }
  char* end = nullptr;
  errno = 0;
  const long count = std::strtol(value, &end, 10);
  if (end != value && *end == '\0' && errno != ERANGE && count >= 0 &&
      count <= INT_MAX) {
    return static_cast<int>(count);
  }
  if (warnings) {
    *warnings << "DeePMD-kit WARNING: Expected a nonnegative integer for "
              << name << ", got '" << value
              << "'. Keeping the current PyTorch setting.\n";
  }
  return 0;
}

struct ThreadSettings {
  explicit ThreadSettings(std::ostream* warnings)
      : intra(thread_count("DP_INTRA_OP_PARALLELISM_THREADS", warnings)),
        inter(thread_count("DP_INTER_OP_PARALLELISM_THREADS", warnings)) {}

  int intra;
  int inter;
};

}  // namespace

const deepmd::Runtime& deepmd::model_runtime(const std::string& model,
                                             const std::string& file_content) {
  if (model.size() < 4 || model.compare(model.size() - 4, 4, ".pt2") != 0) {
    throw deepmd_exception("Expected a .pt2 model file, got '" + model + "'.");
  }
  if (!file_content.empty()) {
    throw deepmd_exception(
        "To load a .pt2 model, pass its path and leave file_content empty.");
  }
  return loaded_runtime();
}

void deepmd::load_op_library() {
  static std::once_flag loaded;
  std::call_once(loaded, [] { load_operators(loaded_runtime()); });
}

void deepmd::get_env_nthreads(int& num_intra_nthreads,
                              int& num_inter_nthreads) {
  const ThreadSettings threads(&std::cerr);
  num_intra_nthreads = threads.intra;
  num_inter_nthreads = threads.inter;
}

std::string deepmd::get_summary(const std::string& prefix) {
  std::ostringstream output;
  const auto field = [&](const char* label, const std::string& value) {
    if (!value.empty()) {
      output << prefix << label << value << '\n';
    }
  };
  field("SDK library path:   ", sdk_directory());
  field("source:             ", global_git_summ);
  field("source branch:      ", global_git_branch);
  field("source commit:      ", global_git_hash);
  field("source commit at:   ", global_git_date);
#if defined(DEEPMD_USE_CUDA)
  field("build variant:      ", "cuda");
#elif defined(DEEPMD_USE_ROCM)
  field("build variant:      ", "rocm");
#else
  field("build variant:      ", "cpu");
#endif
  const ThreadSettings threads(nullptr);
  const auto setting = [](int count) {
    return count ? std::to_string(count) : "0 (keep current PyTorch setting)";
  };
  field("intra_op_parallelism_threads: ", setting(threads.intra));
  field("inter_op_parallelism_threads: ", setting(threads.inter));
  return output.str();
}

void deepmd::print_summary(const std::string& pre) {
  std::cout << get_summary(pre) << std::flush;
}
