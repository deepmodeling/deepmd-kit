// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#include "AtomMap.h"
#include "BackendPlugin.h"
#include "select_map.h"
#include "version.h"

static std::vector<std::string> split(const std::string& input_,
                                      const std::string& delimiter) {
  std::string input = input_;
  size_t pos = 0;
  std::vector<std::string> res;
  while ((pos = input.find(delimiter)) != std::string::npos) {
    res.push_back(input.substr(0, pos));
    input.erase(0, pos + delimiter.length());
  }
  res.push_back(input);
  return res;
}

bool deepmd::model_compatable(std::string& model_version) {
  std::vector<std::string> words_mv = split(model_version, ".");
  std::vector<std::string> words_gmv = split(global_model_version, ".");
  if (words_mv.size() != 2) {
    throw deepmd::deepmd_exception("invalid graph model version string " +
                                   model_version);
  }
  if (words_gmv.size() != 2) {
    throw deepmd::deepmd_exception("invalid supported model version string " +
                                   global_model_version);
  }
  int model_version_major = atoi(words_mv[0].c_str());
  int model_version_minor = atoi(words_mv[1].c_str());
  int MODEL_VERSION_MAJOR = atoi(words_gmv[0].c_str());
  int MODEL_VERSION_MINOR = atoi(words_gmv[1].c_str());
  if (model_version_major != MODEL_VERSION_MAJOR ||
      model_version_minor > MODEL_VERSION_MINOR) {
    return false;
  } else {
    return true;
  }
}

template <typename VALUETYPE>
void deepmd::select_by_type(std::vector<int>& fwd_map,
                            std::vector<int>& bkw_map,
                            int& nghost_real,
                            const std::vector<VALUETYPE>& dcoord_,
                            const std::vector<int>& datype_,
                            const int& nghost,
                            const std::vector<int>& sel_type_) {
  std::vector<int> sel_type(sel_type_);
  sort(sel_type.begin(), sel_type.end());
  int nall = datype_.size();
  int nloc = nall - nghost;
  int nloc_real = 0;
  nghost_real = 0;
  fwd_map.resize(nall);
  bkw_map.clear();
  bkw_map.reserve(nall);
  int cc = 0;
  for (int ii = 0; ii < nall; ++ii) {
    // exclude virtual sites
    // select the type with id < ntypes
    if (binary_search(sel_type.begin(), sel_type.end(), datype_[ii])) {
      bkw_map.push_back(ii);
      if (ii < nloc) {
        nloc_real += 1;
      } else {
        nghost_real += 1;
      }
      fwd_map[ii] = cc;
      cc++;
    } else {
      fwd_map[ii] = -1;
    }
  }
  assert((nloc_real + nghost_real) == bkw_map.size());
}

template void deepmd::select_by_type<double>(std::vector<int>& fwd_map,
                                             std::vector<int>& bkw_map,
                                             int& nghost_real,
                                             const std::vector<double>& dcoord_,
                                             const std::vector<int>& datype_,
                                             const int& nghost,
                                             const std::vector<int>& sel_type_);

template void deepmd::select_by_type<float>(std::vector<int>& fwd_map,
                                            std::vector<int>& bkw_map,
                                            int& nghost_real,
                                            const std::vector<float>& dcoord_,
                                            const std::vector<int>& datype_,
                                            const int& nghost,
                                            const std::vector<int>& sel_type_);

template <typename VALUETYPE>
void deepmd::select_real_atoms(std::vector<int>& fwd_map,
                               std::vector<int>& bkw_map,
                               int& nghost_real,
                               const std::vector<VALUETYPE>& dcoord_,
                               const std::vector<int>& datype_,
                               const int& nghost,
                               const int& ntypes) {
  std::vector<int> sel_type;
  for (int ii = 0; ii < ntypes; ++ii) {
    sel_type.push_back(ii);
  }
  deepmd::select_by_type(fwd_map, bkw_map, nghost_real, dcoord_, datype_,
                         nghost, sel_type);
}

template void deepmd::select_real_atoms<double>(
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nghost_real,
    const std::vector<double>& dcoord_,
    const std::vector<int>& datype_,
    const int& nghost,
    const int& ntypes);

template void deepmd::select_real_atoms<float>(
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nghost_real,
    const std::vector<float>& dcoord_,
    const std::vector<int>& datype_,
    const int& nghost,
    const int& ntypes);

template <typename VALUETYPE>
void deepmd::select_real_atoms_coord(std::vector<VALUETYPE>& dcoord,
                                     std::vector<int>& datype,
                                     std::vector<VALUETYPE>& aparam,
                                     int& nghost_real,
                                     std::vector<int>& fwd_map,
                                     std::vector<int>& bkw_map,
                                     int& nall_real,
                                     int& nloc_real,
                                     const std::vector<VALUETYPE>& dcoord_,
                                     const std::vector<int>& datype_,
                                     const std::vector<VALUETYPE>& aparam_,
                                     const int& nghost,
                                     const int& ntypes,
                                     const int& nframes,
                                     const int& daparam,
                                     const int& nall,
                                     const bool aparam_nall) {
  select_real_atoms(fwd_map, bkw_map, nghost_real, dcoord_, datype_, nghost,
                    ntypes);
  // resize to nall_real
  nall_real = bkw_map.size();
  nloc_real = nall_real - nghost_real;
  dcoord.resize(static_cast<size_t>(nframes) * nall_real * 3);
  datype.resize(nall_real);
  // Coordinate buffers can contain an extended atom set while aparam keeps
  // the caller's original atom stride (for example DeepSpin virtual atoms).
  // Infer the coordinate stride from its own frame-major buffer instead of
  // reusing the aparam atom count supplied through ``nall``.
  const int coord_nall = dcoord_.size() / static_cast<size_t>(nframes) / 3;
  assert(static_cast<size_t>(nframes) * coord_nall * 3 == dcoord_.size());
  select_map<VALUETYPE>(dcoord, dcoord_, fwd_map, 3, nframes, nall_real,
                        coord_nall);
  select_map<int>(datype, datype_, fwd_map, 1);
  // aparam
  if (daparam > 0) {
    // Atomic parameters store ``daparam`` consecutive components per atom.
    // Keep the allocation consistent with the stride passed to ``select_map``
    // below so every remapped component has a valid destination element.
    aparam.resize(static_cast<size_t>(nframes) *
                  (aparam_nall ? nall_real : nloc_real) * daparam);
    select_map<VALUETYPE>(aparam, aparam_, fwd_map, daparam, nframes,
                          (aparam_nall ? nall_real : nloc_real),
                          (aparam_nall ? nall : (nall - nghost)));
  }
}

template void deepmd::select_real_atoms_coord<double>(
    std::vector<double>& dcoord,
    std::vector<int>& datype,
    std::vector<double>& aparam,
    int& nghost_real,
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nall_real,
    int& nloc_real,
    const std::vector<double>& dcoord_,
    const std::vector<int>& datype_,
    const std::vector<double>& aparam_,
    const int& nghost,
    const int& ntypes,
    const int& nframes,
    const int& daparam,
    const int& nall,
    const bool aparam_nall);

template void deepmd::select_real_atoms_coord<float>(
    std::vector<float>& dcoord,
    std::vector<int>& datype,
    std::vector<float>& aparam,
    int& nghost_real,
    std::vector<int>& fwd_map,
    std::vector<int>& bkw_map,
    int& nall_real,
    int& nloc_real,
    const std::vector<float>& dcoord_,
    const std::vector<int>& datype_,
    const std::vector<float>& aparam_,
    const int& nghost,
    const int& ntypes,
    const int& nframes,
    const int& daparam,
    const int& nall,
    const bool aparam_nall);

void deepmd::remap_comm_sendlist(std::vector<std::vector<int>>& new_sendlist,
                                 std::vector<int>& new_sendnum,
                                 std::vector<int>& new_recvnum,
                                 const InputNlist& lmp_list,
                                 const std::vector<int>& fwd_map) {
  int nswap = lmp_list.nswap;
  new_sendlist.resize(nswap);
  new_sendnum.resize(nswap);
  new_recvnum.resize(nswap);

  for (int s = 0; s < nswap; ++s) {
    int orig_sendnum = lmp_list.sendnum[s];
    new_sendlist[s].clear();
    new_sendlist[s].reserve(orig_sendnum);

    for (int k = 0; k < orig_sendnum; ++k) {
      int orig_idx = lmp_list.sendlist[s][k];
      int real_idx = fwd_map[orig_idx];
      if (real_idx >= 0) {
        new_sendlist[s].push_back(real_idx);
      }
    }
    new_sendnum[s] = static_cast<int>(new_sendlist[s].size());

    // Independently compute recvnum using firstrecv range.
    // In MPI, sendnum and recvnum are independent per process.
    int firstrecv = lmp_list.firstrecv[s];
    int orig_recvnum = lmp_list.recvnum[s];
    int recv_count = 0;
    for (int k = 0; k < orig_recvnum; ++k) {
      int orig_idx = firstrecv + k;
      if (fwd_map[orig_idx] >= 0) {
        ++recv_count;
      }
    }
    new_recvnum[s] = recv_count;
  }
}

std::vector<std::intptr_t> deepmd::pack_comm_sendlist_pointers(
    int* const* sendlist, int nswap) {
  std::vector<std::intptr_t> pointer_addresses;
  pointer_addresses.reserve(nswap);
  for (int iswap = 0; iswap < nswap; ++iswap) {
    pointer_addresses.push_back(
        reinterpret_cast<std::intptr_t>(sendlist[iswap]));
  }
  return pointer_addresses;
}

void deepmd::NeighborListData::copy_from_nlist(const InputNlist& inlist,
                                               const int natoms) {
  int inum = natoms >= 0 ? natoms : inlist.inum;
  ilist.resize(inum);
  jlist.resize(inum);
  // Guard against an empty subdomain (inum == 0) and atoms with zero
  // neighbours (jnum == 0): `&vec[0]` is undefined behaviour for an
  // empty vector and libstdc++ debug-mode asserts on it. Use data()
  // and skip the copy when the count is zero.
  if (inum > 0) {
    memcpy(ilist.data(), inlist.ilist, inum * sizeof(int));
  }
  for (int ii = 0; ii < inum; ++ii) {
    int jnum = inlist.numneigh[ii];
    jlist[ii].resize(jnum);
    if (jnum > 0) {
      memcpy(jlist[ii].data(), inlist.firstneigh[ii], jnum * sizeof(int));
      for (int jj = 0; jj < jnum; ++jj) {
        jlist[ii][jj] &= inlist.mask;
      }
    }
  }
}

void deepmd::NeighborListData::shuffle(const AtomMap& map) {
  const std::vector<int>& fwd_map = map.get_fwd_map();
  shuffle(fwd_map);
}

void deepmd::NeighborListData::shuffle(const std::vector<int>& fwd_map) {
  int nloc = fwd_map.size();
  for (unsigned ii = 0; ii < ilist.size(); ++ii) {
    if (ilist[ii] >= 0 && ilist[ii] < nloc) {
      ilist[ii] = fwd_map[ilist[ii]];
    }
  }
  for (unsigned ii = 0; ii < jlist.size(); ++ii) {
    for (unsigned jj = 0; jj < jlist[ii].size(); ++jj) {
      if (jlist[ii][jj] >= 0 && jlist[ii][jj] < nloc) {
        jlist[ii][jj] = fwd_map[jlist[ii][jj]];
      }
    }
  }
}

void deepmd::NeighborListData::shuffle_exclude_empty(
    const std::vector<int>& fwd_map) {
  shuffle(fwd_map);
  std::vector<int> new_ilist;
  std::vector<std::vector<int>> new_jlist;
  new_ilist.reserve(ilist.size());
  new_jlist.reserve(jlist.size());
  for (int ii = 0; ii < ilist.size(); ++ii) {
    if (ilist[ii] >= 0) {
      new_ilist.push_back(ilist[ii]);
    }
  }
  int new_inum = new_ilist.size();
  for (int ii = 0; ii < jlist.size(); ++ii) {
    if (ilist[ii] >= 0) {
      std::vector<int> tmp_jlist;
      tmp_jlist.reserve(jlist[ii].size());
      for (int jj = 0; jj < jlist[ii].size(); ++jj) {
        if (jlist[ii][jj] >= 0) {
          tmp_jlist.push_back(jlist[ii][jj]);
        }
      }
      new_jlist.push_back(tmp_jlist);
    }
  }
  ilist = new_ilist;
  jlist = new_jlist;
}
void deepmd::NeighborListData::padding() {
  size_t max_length = 0;
  for (const auto& row : jlist) {
    max_length = std::max(max_length, row.size());
  }

  for (int i = 0; i < jlist.size(); i++) {
    jlist[i].resize(max_length, -1);
  }
}

void deepmd::NeighborListData::make_inlist(InputNlist& inlist) {
  int nloc = ilist.size();
  numneigh.resize(nloc);
  firstneigh.resize(nloc);
  for (int ii = 0; ii < nloc; ++ii) {
    numneigh[ii] = jlist[ii].size();
    // `&vec[0]` is undefined behaviour for empty vectors (libstdc++
    // debug mode asserts on it).  When numneigh[ii] is 0 the pointer is
    // never dereferenced; use vector::data() which is well-defined for
    // empty vectors.  Mirrors the fix in convert_nlist.
    firstneigh[ii] = jlist[ii].data();
  }
  inlist.inum = nloc;
  inlist.ilist = ilist.data();
  inlist.numneigh = numneigh.data();
  inlist.firstneigh = firstneigh.data();
}

void throw_env_not_set_warning(std::string env_name) {
  std::cerr << "DeePMD-kit WARNING: Environmental variable " << env_name
            << " is not set. "
            << "Tune " << env_name << " for the best performance. "
            << "See https://deepmd.rtfd.io/parallelism/ for more information."
            << std::endl;
}

void deepmd::get_env_nthreads(int& num_intra_nthreads,
                              int& num_inter_nthreads) {
  num_intra_nthreads = 0;
  num_inter_nthreads = 0;
  const char* env_intra_nthreads =
      std::getenv("DP_INTRA_OP_PARALLELISM_THREADS");
  const char* env_inter_nthreads =
      std::getenv("DP_INTER_OP_PARALLELISM_THREADS");
  // backward compatibility
  const char* env_intra_nthreads_tf =
      std::getenv("TF_INTRA_OP_PARALLELISM_THREADS");
  const char* env_inter_nthreads_tf =
      std::getenv("TF_INTER_OP_PARALLELISM_THREADS");
  const char* env_omp_nthreads = std::getenv("OMP_NUM_THREADS");
  if (env_intra_nthreads &&
      std::string(env_intra_nthreads) != std::string("") &&
      atoi(env_intra_nthreads) >= 0) {
    num_intra_nthreads = atoi(env_intra_nthreads);
  } else if (env_intra_nthreads_tf &&
             std::string(env_intra_nthreads_tf) != std::string("") &&
             atoi(env_intra_nthreads_tf) >= 0) {
    num_intra_nthreads = atoi(env_intra_nthreads_tf);
  } else {
    throw_env_not_set_warning("DP_INTRA_OP_PARALLELISM_THREADS");
  }
  if (env_inter_nthreads &&
      std::string(env_inter_nthreads) != std::string("") &&
      atoi(env_inter_nthreads) >= 0) {
    num_inter_nthreads = atoi(env_inter_nthreads);
  } else if (env_inter_nthreads_tf &&
             std::string(env_inter_nthreads_tf) != std::string("") &&
             atoi(env_inter_nthreads_tf) >= 0) {
    num_inter_nthreads = atoi(env_inter_nthreads_tf);
  } else {
    throw_env_not_set_warning("DP_INTER_OP_PARALLELISM_THREADS");
  }
  if (!(env_omp_nthreads && std::string(env_omp_nthreads) != std::string("") &&
        atoi(env_omp_nthreads) >= 0)) {
    throw_env_not_set_warning("OMP_NUM_THREADS");
  }
}

void deepmd::load_op_library() { load_op_library(DPBackend::Unknown); }

std::string deepmd::name_prefix(const std::string& scope) {
  std::string prefix = "";
  if (scope != "") {
    prefix = scope + "/";
  }
  return prefix;
}

template void deepmd::select_map<int>(std::vector<int>& out,
                                      const std::vector<int>& in,
                                      const std::vector<int>& idx_map,
                                      const int& stride,
                                      const int& nframes,
                                      const int& nall1,
                                      const int& nall2);

template void deepmd::select_map<int>(
    typename std::vector<int>::iterator out,
    const typename std::vector<int>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& nall1,
    const int& nall2);

template void deepmd::select_map_inv<int>(std::vector<int>& out,
                                          const std::vector<int>& in,
                                          const std::vector<int>& idx_map,
                                          const int& stride);

template void deepmd::select_map_inv<int>(
    typename std::vector<int>::iterator out,
    const typename std::vector<int>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

template void deepmd::select_map<float>(std::vector<float>& out,
                                        const std::vector<float>& in,
                                        const std::vector<int>& idx_map,
                                        const int& stride,
                                        const int& nframes,
                                        const int& nall1,
                                        const int& nall2);

template void deepmd::select_map<float>(
    typename std::vector<float>::iterator out,
    const typename std::vector<float>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& nall1,
    const int& nall2);

template void deepmd::select_map_inv<float>(std::vector<float>& out,
                                            const std::vector<float>& in,
                                            const std::vector<int>& idx_map,
                                            const int& stride);

template void deepmd::select_map_inv<float>(
    typename std::vector<float>::iterator out,
    const typename std::vector<float>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

template void deepmd::select_map<double>(std::vector<double>& out,
                                         const std::vector<double>& in,
                                         const std::vector<int>& idx_map,
                                         const int& stride,
                                         const int& nframes,
                                         const int& nall1,
                                         const int& nall2);

template void deepmd::select_map<double>(
    typename std::vector<double>::iterator out,
    const typename std::vector<double>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride,
    const int& nframes,
    const int& nall1,
    const int& nall2);

template void deepmd::select_map_inv<double>(std::vector<double>& out,
                                             const std::vector<double>& in,
                                             const std::vector<int>& idx_map,
                                             const int& stride);

template void deepmd::select_map_inv<double>(
    typename std::vector<double>::iterator out,
    const typename std::vector<double>::const_iterator in,
    const std::vector<int>& idx_map,
    const int& stride);

void deepmd::read_file_to_string(std::string model, std::string& file_content) {
  // generated by GitHub Copilot
  std::ifstream file(model);
  if (file.is_open()) {
    std::stringstream buffer;
    buffer << file.rdbuf();
    file_content = buffer.str();
    file.close();
  } else {
    throw deepmd::deepmd_exception("Failed to open file: " + model);
  }
}

void deepmd::convert_pbtxt_to_pb(std::string fn_pb_txt, std::string fn_pb) {
  convert_pbtxt_to_pb_from_plugin(fn_pb_txt, fn_pb);
}

void deepmd::print_summary(const std::string& pre) {
  int num_intra_nthreads, num_inter_nthreads;
  deepmd::get_env_nthreads(num_intra_nthreads, num_inter_nthreads);
  std::cout << pre << "installed to:       " + global_install_prefix << "\n";
  std::cout << pre << "source:             " + global_git_summ << "\n";
  std::cout << pre << "source branch:      " + global_git_branch << "\n";
  std::cout << pre << "source commit:      " + global_git_hash << "\n";
  std::cout << pre << "source commit at:   " + global_git_date << "\n";
  std::cout << pre << "support model ver.: " + global_model_version << "\n";
#if defined(GOOGLE_CUDA)
  std::cout << pre << "build variant:      cuda"
            << "\n";
#elif defined(TENSORFLOW_USE_ROCM)
  std::cout << pre << "build variant:      rocm"
            << "\n";
#else
  std::cout << pre << "build variant:      cpu"
            << "\n";
#endif
  std::cout << pre
            << "set tf intra_op_parallelism_threads: " << num_intra_nthreads
            << "\n";
  std::cout << pre
            << "set tf inter_op_parallelism_threads: " << num_inter_nthreads
            << std::endl;
}

deepmd::DPBackend deepmd::get_backend(const std::string& model) {
  auto has_suffix = [](const std::string& value, const std::string& suffix) {
    return value.length() >= suffix.length() &&
           value.substr(value.length() - suffix.length()) == suffix;
  };
  if (model.length() >= 4 && model.substr(model.length() - 4) == ".pth") {
    return deepmd::DPBackend::PyTorch;
  } else if (model.length() >= 4 &&
             model.substr(model.length() - 4) == ".pt2") {
    return deepmd::DPBackend::PyTorchExportable;
  } else if (model.length() >= 3 && model.substr(model.length() - 3) == ".pb") {
    return deepmd::DPBackend::TensorFlow;
  } else if (has_suffix(model, ".savedmodel") ||
             has_suffix(model, ".savedmodeltf")) {
    return deepmd::DPBackend::JAX;
  } else if ((model.length() >= 5 &&
              model.substr(model.length() - 5) == ".json") ||
             (model.length() >= 8 &&
              model.substr(model.length() - 8) == ".pdmodel")) {
    return deepmd::DPBackend::Paddle;
  }
  throw deepmd::deepmd_exception("Unsupported model file format");
}
