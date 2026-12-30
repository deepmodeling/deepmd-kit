// SPDX-License-Identifier: LGPL-3.0-or-later
#include "Runtime.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <vector>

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

std::string library_file_name(const std::string& library_name) {
#if defined(_WIN32)
  return library_name + ".dll";
#elif defined(__APPLE__)
  return "lib" + library_name + ".dylib";
#else
  return "lib" + library_name + ".so";
#endif
}

void* open_library(const std::string& path, std::string& error) {
#if defined(_WIN32)
  HMODULE handle = LoadLibraryA(path.c_str());
  if (handle == nullptr) {
    error = "LoadLibrary failed";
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

// CMake MODULE libraries use .so even on macOS.
#if defined(_WIN32)
constexpr char kOperatorLibrary[] = "deepmd_op_pt.dll";
#else
constexpr char kOperatorLibrary[] = "libdeepmd_op_pt.so";
#endif

#if defined(__linux__)
int loaded_module(dl_phdr_info* info, size_t, void* data) {
  const char* slash = std::strrchr(info->dlpi_name, '/');
  return std::strcmp(slash ? slash + 1 : info->dlpi_name,
                     static_cast<const std::string*>(data)->c_str()) == 0;
}

bool reuse_pt_operator(std::string name, const std::string& path) {
  // Absolute paths bypass SONAME matching and can register the same PyTorch
  // schemas twice. Older MODULE builds have no SONAME to look up by name.
  void* handle = dlopen(name.c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (handle == nullptr && !dl_iterate_phdr(loaded_module, &name)) {
    return false;
  }
  if (handle != nullptr) {
    const auto same_build = reinterpret_cast<int (*)(const char*)>(
        dlsym(handle, "deepmd_pt_same_build"));
    const bool compatible =
        same_build && (path == name || same_build(path.c_str()));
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
  const auto name = library_file_name("deepmd_runtime");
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
    const auto entry = reinterpret_cast<decltype(&deepmd_runtime_v4)>(
        GetProcAddress(reinterpret_cast<HMODULE>(handle), "deepmd_runtime_v4"));
#else
    const auto entry = reinterpret_cast<decltype(&deepmd_runtime_v4)>(
        dlsym(handle, "deepmd_runtime_v4"));
#endif
    if (entry) {
      if (const auto* runtime = entry(deepmd::kRuntimeCxxAbi)) {
        // Models and registered operators retain code in the runtime for
        // the life of the process. Only rejected libraries are unloaded.
        return runtime;
      }
      errors << "\n  " << path << ": incompatible C++ ABI";
    } else {
      errors << "\n  " << path << ": missing deepmd_runtime_v4";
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

}  // namespace

const deepmd::Runtime& deepmd::model_runtime(const std::string& model,
                                             const std::string& file_content) {
  if (model.size() < 4 || model.compare(model.size() - 4, 4, ".pt2") != 0) {
    throw deepmd_exception("Expected a .pt2 model file, got '" + model + "'.");
  }
  if (!file_content.empty()) {
    throw deepmd_exception(
        "In-memory file_content loading is not supported for .pt2 models. "
        "Please provide a file path instead.");
  }
  return loaded_runtime();
}

void deepmd::load_op_library() {
  static std::once_flag loaded;
  std::call_once(loaded, [] { load_operators(loaded_runtime()); });
}

void deepmd::print_summary(const std::string& pre) {
  int num_intra_nthreads, num_inter_nthreads;
  deepmd::get_env_nthreads(num_intra_nthreads, num_inter_nthreads);
  const auto& directory = sdk_directory();
  if (!directory.empty()) {
    std::cout << pre << "SDK library path:   " << directory << "\n";
  }
  std::cout << pre << "source:             " + global_git_summ << "\n";
  std::cout << pre << "source branch:      " + global_git_branch << "\n";
  std::cout << pre << "source commit:      " + global_git_hash << "\n";
  std::cout << pre << "source commit at:   " + global_git_date << "\n";
#if defined(DEEPMD_USE_CUDA)
  std::cout << pre << "build variant:      cuda"
            << "\n";
#elif defined(DEEPMD_USE_ROCM)
  std::cout << pre << "build variant:      rocm"
            << "\n";
#else
  std::cout << pre << "build variant:      cpu"
            << "\n";
#endif
  std::cout << pre << "intra_op_parallelism_threads: " << num_intra_nthreads
            << "\n";
  std::cout << pre << "inter_op_parallelism_threads: " << num_inter_nthreads
            << std::endl;
}
