// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef BUILD_PYTORCH
// AOTInductor package loader requires a header that may not exist on all
// platforms (e.g. macOS x86_64).  Disable pt_expt support when missing.
#if __has_include(<torch/csrc/inductor/aoti_package/model_package_loader.h>)
#define BUILD_PT_EXPT 1
#else
#define BUILD_PT_EXPT 0
#endif

#if BUILD_PT_EXPT

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>

#include "DeepPot.h"
#include "graph_assembly.h"

// Backend implementation types remain private to the plugin.
namespace deepmd::ptexpt {
class ModelPackage;
struct CanonicalInputs;
struct CanonicalRequest;
class TempFile;
class ChargeStateFold;
class GlobalAtomCount;
class CanonicalExecution;
class CanonicalPlanner;
class PinnedCell;
struct HaloTensors;
}  // namespace deepmd::ptexpt

namespace torch::inductor {
class AOTIModelPackageLoader;
}

namespace deepmd {
/**
 * @brief PyTorch Exportable (AOTInductor .pt2) implementation for Deep
 *Potential.
 **/
class DeepPotPTExpt : public DeepPotBackend,
                      public ModelCitations,
                      public PackedCanonical {
 public:
  /**
   * @brief DP constructor without initialization.
   **/
  DeepPotPTExpt();
  virtual ~DeepPotPTExpt();
  /**
   * @brief DP constructor with initialization.
   * @param[in] model The name of the .pt2 model file.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_content Unsupported for .pt2 files. Must be empty.
   **/
  DeepPotPTExpt(const std::string& model,
                const int& gpu_rank = 0,
                const std::string& file_content = "");
  /**
   * @brief Initialize the DP.
   * @param[in] model The name of the .pt2 model file.
   * @param[in] gpu_rank The GPU rank. Default is 0.
   * @param[in] file_content Unsupported for .pt2 files. Must be empty.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "");

 private:
  friend class ptexpt::ModelPackage;
  friend struct ptexpt::CanonicalInputs;
  friend struct ptexpt::CanonicalRequest;

  /**
   * @brief Evaluate with nlist (LAMMPS path — extended forces).
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin,
               const bool atomic);
  /**
   * @brief Evaluate without nlist (standalone — builds nlist, folds back).
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin,
               const bool atomic);

 public:
  double cutoff() const {
    assert(inited);
    return rcut;
  };
  int numb_types() const {
    assert(inited);
    return ntypes;
  };
  int numb_types_spin() const {
    assert(inited);
    return 0;
  };
  int dim_fparam() const {
    assert(inited);
    return dfparam;
  };
  int dim_aparam() const {
    assert(inited);
    return daparam;
  };
  /**
   * @brief The width of a charge/spin condition this model accepts.
   *
   * This is the width a caller names a condition with, which is not in
   * general the width of the conditioning input of the compiled forward:
   * compression folds the condition into frozen tables and so removes it from
   * the argument list, leaving a model that still serves a condition through
   * the fold shipped beside the inference lower.
   **/
  int dim_chg_spin() const override {
    assert(inited);
    return settable_chgspin;
  };
  /**
   * @brief Fix the charge/spin condition served for the rest of the run.
   *
   * The condition reaches the model by one of two routes, and this sets both
   * so that the caller does not depend on how the model was frozen.  It
   * becomes the condition of every later forward pass that is not given one
   * explicitly.  A compressed descriptor additionally carries the condition
   * inside frozen tables that the compiled lower holds as constants; when the
   * archive ships the fold that rebuilds them, it runs here and the resulting
   * tables are written over those constants.
   *
   * Intended to be called once, before inference, since overwriting the
   * constants of a loaded module is not safe to interleave with a forward
   * pass.
   *
   * @param[in] charge_spin The condition, of length ``dim_chg_spin()``.
   **/
  void set_charge_spin(const std::vector<double>& charge_spin) override;

  bool requires_global_natoms() const override;
  void set_global_natoms(std::int64_t count) override;
  void get_type_map(std::string& type_map);
  bool is_aparam_nall() const {
    assert(inited);
    return aparam_nall;
  };
  bool has_default_fparam() const {
    assert(inited);
    return has_default_fparam_;
  };

  // forward to template class (no charge_spin — uses default_chg_spin_
  // fallback)
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const bool atomic);
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const bool atomic);
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const bool atomic);
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const bool atomic);
  void computew_mixed_type(std::vector<double>& ener,
                           std::vector<double>& force,
                           std::vector<double>& virial,
                           std::vector<double>& atom_energy,
                           std::vector<double>& atom_virial,
                           const int& nframes,
                           const std::vector<double>& coord,
                           const std::vector<int>& atype,
                           const std::vector<double>& box,
                           const std::vector<double>& fparam,
                           const std::vector<double>& aparam,
                           const bool atomic);
  void computew_mixed_type(std::vector<double>& ener,
                           std::vector<float>& force,
                           std::vector<float>& virial,
                           std::vector<float>& atom_energy,
                           std::vector<float>& atom_virial,
                           const int& nframes,
                           const std::vector<float>& coord,
                           const std::vector<int>& atype,
                           const std::vector<float>& box,
                           const std::vector<float>& fparam,
                           const std::vector<float>& aparam,
                           const bool atomic);

  // charge_spin overloads — pass runtime charge/spin per call
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew_mixed_type(std::vector<double>& ener,
                           std::vector<double>& force,
                           std::vector<double>& virial,
                           std::vector<double>& atom_energy,
                           std::vector<double>& atom_virial,
                           const int& nframes,
                           const std::vector<double>& coord,
                           const std::vector<int>& atype,
                           const std::vector<double>& box,
                           const std::vector<double>& fparam,
                           const std::vector<double>& aparam,
                           const std::vector<double>& charge_spin,
                           const bool atomic) override;
  void computew_mixed_type(std::vector<double>& ener,
                           std::vector<float>& force,
                           std::vector<float>& virial,
                           std::vector<float>& atom_energy,
                           std::vector<float>& atom_virial,
                           const int& nframes,
                           const std::vector<float>& coord,
                           const std::vector<int>& atype,
                           const std::vector<float>& box,
                           const std::vector<float>& fparam,
                           const std::vector<float>& aparam,
                           const std::vector<double>& charge_spin,
                           const bool atomic) override;

  /** @brief Compatibility overload using stored frame and atomic parameters. */
  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const double* d_edge_vec,
                         const int nloc,
                         const int nedge) override;

  /**
   * @brief Fully device-resident inference for graph-input .pt2 models.
   *
   * Runs the exported model directly on a GPU-built neighbor graph,
   * keeping coordinates, the edge graph and the outputs on the device.  All
   * pointers reference GPU memory on the model's device.  ``edge_index`` is the
   * flattened [2, nedge] edge graph (row 0 = neighbor/source, row 1 =
   * center/destination); ``edge_vec`` is the matching minimum-image bond vector
   * ``r_neighbor - r_center``.  Outputs are written device-to-device.
   *
   * @param[out] d_atom_energy Per-atom energy, GPU [nloc].
   * @param[out] d_force Per-node force, GPU [nall_nodes * 3] row-major.
   * @param[out] d_atom_virial Per-node virial, GPU [nall_nodes * 9] row-major.
   * @param[in] d_coord Coordinates, GPU [nall_nodes * 3] row-major.
   * @param[in] d_atype Atom types, GPU [nall_nodes].
   * @param[in] d_edge_index Destination-major [source, destination] edge graph,
   *   GPU [2 * nedge].
   * @param[in] d_edge_vec Minimum-image bond vectors, GPU [nedge * 3].
   * @param[in] nloc Number of local atoms.
   * @param[in] nedge Number of physical edges (dummy edges added internally).
   * @param[in] fparam Host-resident frame parameters, or empty for the stored
   *   default.
   * @param[in] aparam Host-resident per-atom parameters, or empty for none.
   * @param[in] nall_nodes Graph node count: 0 (or nloc) folds ghosts onto local
   *   owners; nall_nodes > nloc keeps the extended (local + ghost) node set.
   * @param[in] comm_nlist Communication neighbor list for the extended node
   * set; required by a message-passing model under domain decomposition,
   * nullptr otherwise.
   */
  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const double* d_edge_vec,
                         const int nloc,
                         const int nedge,
                         const std::vector<double>& fparam,
                         const std::vector<double>& aparam,
                         const int nall_nodes,
                         const InputNlist* comm_nlist) override;
  void compute_canonical_graph_gpu(
      double* d_atom_energy,
      double* d_force,
      double* d_virial,
      double* d_atom_virial,
      const std::int64_t* d_atype,
      const void* d_source,
      DP_CanonicalIndexWidth index_width,
      const float* d_edge_vec,
      const std::int64_t* d_destination_row_ptr,
      const std::int64_t* d_source_row_ptr,
      const std::int64_t* d_source_order,
      const double* d_coord,
      void* world,
      const DP_HaloExchange* halo,
      const double* box,
      const std::int64_t nloc,
      const std::int64_t nall_nodes,
      const std::int64_t edge_storage,
      void* stream,
      const DP_CanonicalStep* step = nullptr) override;
  /**
   * @brief FP32 edge-vector overload for compressed graph artifacts.
   *
   * The model metadata must declare ``graph_edge_dtype == "float32"``. The
   * remaining graph and output contracts are identical to the FP64 overload.
   */
  void compute_edges_gpu(double* d_atom_energy,
                         double* d_force,
                         double* d_atom_virial,
                         const double* d_coord,
                         const int* d_atype,
                         const int* d_edge_index,
                         const float* d_edge_vec,
                         const int nloc,
                         const int nedge,
                         const std::vector<double>& fparam,
                         const std::vector<double>& aparam,
                         const int nall_nodes,
                         const InputNlist* comm_nlist) override;
  /**
   * @brief Whether the loaded artifact accepts the device-edge API.
   */
  bool supports_device_edge_inference() const override;
  /**
   * @brief Whether the loaded graph artifact consumes FP32 edge vectors.
   */
  bool uses_fp32_edge_vectors() const override;
  bool uses_canonical_graph_inference() const override;
  bool canonical_graph_requires_source_csr() const override;
  bool canonical_graph_requires_halo() const override;
  bool has_long_range() const override;

 private:
  template <typename EDGE_TYPE>
  void compute_edges_gpu_impl(double* d_atom_energy,
                              double* d_force,
                              double* d_atom_virial,
                              const double* d_coord,
                              const int* d_atype,
                              const int* d_edge_index,
                              const EDGE_TYPE* d_edge_vec,
                              const int nloc,
                              const int nedge,
                              const std::vector<double>& fparam,
                              const std::vector<double>& aparam,
                              const int nall_nodes,
                              const InputNlist* comm_nlist);
  bool inited;
  // Every width below is a property of the loaded archive.  They read as zero
  // until ``init`` has run, so that a query on an uninitialised backend
  // answers "none" rather than whatever the allocation happened to hold.
  int ntypes = 0;
  int dfparam = 0;
  int daparam = 0;
  // Conditioning width of the compiled forward's argument list.  Zero for a
  // model that carries no condition, and also for a compressed one, whose
  // condition lives in frozen tables rather than in an input.  Every gate that
  // decides whether to hand the forward a condition tensor reads this.
  int dchgspin = 0;
  // Width of a charge state this model can be given; see ``dim_chg_spin()``.
  int settable_chgspin = 0;
  bool aparam_nall;
  bool has_default_fparam_;
  std::vector<double> default_fparam_;
  std::vector<double> default_chg_spin_;
  std::unique_ptr<ptexpt::GlobalAtomCount> global_count_;
  /** Half-open row range of each charge-state value, from the archive. */
  std::vector<std::pair<double, double> > chg_spin_table_ranges_;
  double rcut;
  int gpu_id;
  bool gpu_enabled;
  std::vector<std::string> type_map;
  std::vector<std::string> output_keys;  // sorted internal output key names
  bool do_atomic_virial;  // whether model was exported with atomic virial corr
  int nnei;               // expected nlist nnei dimension (= sum(sel))
  // Preserve the offsets of graph fields in the installed plugin ABI.
  bool reserved_ = false;
  bool lower_input_is_graph_ = false;
  bool lower_input_is_canonical_ = false;
  // Whether the canonical force assembly groups edges by source, which makes
  // the source CSR an input of every evaluation rather than of the per-atom
  // virial alone.
  bool canonical_requires_source_csr_ = false;
  bool canonical_replicated_domain_ = false;
  // Whether the compact lower reads the reverse of every edge, which a
  // single-domain neighbor list then has to hold.
  bool canonical_requires_reciprocal_ = false;
  // Two-entry source CSR placeholders that decline the per-atom virial.
  at::Tensor source_row_placeholder_;
  at::Tensor source_order_placeholder_;
  bool graph_edge_fp32_ = false;
  // The model carries a long-range module, whose lower reads the topologies
  // of the frame after its other inputs: the pair lists, and the mesh of the
  // cell of a module that serves periodic systems, for the graph lower; the
  // node positions, the communicator of the ranks and the cell for the compact
  // canonical lower.
  bool long_range_ = false;
  // The module serves periodic systems, on a mesh of at most this spacing.
  bool long_range_periodic_ = false;
  double mesh_spacing_ = 0.0;
  NeighborListData nlist_data;
  at::Tensor mapping_tensor;           // cached mapping tensor (LAMMPS path)
  std::vector<std::int64_t> mapping_;  // cached mapping vector (LAMMPS path)
  at::Tensor firstneigh_tensor;        // cached nlist tensor (LAMMPS path)
  at::Tensor edge_index_tensor;        // cached local edge graph (LAMMPS path)
  at::Tensor edge_index_ext_tensor;  // cached extended edge graph (LAMMPS path)
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
  // The cell input of the device-resident evaluations of a model with a
  // long-range module, in pinned memory that a replay reads again.
  std::unique_ptr<deepmd::ptexpt::PinnedCell> long_range_cell_;
  // The charge/spin condition of the device-resident evaluations of a compact
  // lower that reads it as an input, on the model device, which a replay reads
  // again and ``set_charge_spin`` rewrites in place; undefined otherwise.
  torch::Tensor canonical_charge_spin_;
  // The mesh size of the cell of the last device-resident evaluation of a
  // model with a long-range module, zero for a non-periodic frame, and the
  // evaluations since it last changed, counted up to the number of calls for
  // which a changed mesh is evaluated eagerly before it is captured again.
  std::optional<std::array<std::int64_t, 3> > long_range_mesh_;
  std::int64_t long_range_mesh_calls_ = 0;
  std::unique_ptr<ptexpt::CanonicalPlanner> planner_;
  std::int64_t condition_generation_ = 0;
  // CUDA-graph replay of repeated device-resident canonical evaluations,
  // declared after the loader, the cell and the condition so that the graph
  // is released before the constants, the cell and the condition it reads.
  std::unique_ptr<deepmd::ptexpt::CanonicalExecution> canonical_execution_;
  // Serializes the runs of the model, which runs on a single-threaded runner,
  // the device-resident entry points, whose replay of canonical evaluations
  // keeps its graph across calls, and the replacement of the constants. The
  // mutex is recursive because a replayed evaluation enters the runner again.
  mutable std::recursive_mutex evaluation_mutex_;
  // Optional AOTInductor artifact for multi-rank message-passing inference,
  // loaded only when the .pt2 metadata declares ``has_comm_artifact``. It is
  // required when ghost features must be exchanged across ranks inside the
  // forward pass.  ``with_comm_tempfile_`` owns the extracted nested .pt2 for
  // the lifetime of ``with_comm_loader``.
  bool has_comm_artifact_ = false;
  // Whether the descriptor performs message passing.
  bool has_message_passing_ = false;
  // All ranks agree on nonempty node sets at each synchronized rebuild.
  // The result remains valid while the host reuses the neighbor list.
  bool graph_comm_preflight_done_ = false;
  // Whether the primary graph program reads the halo send list and swaps.
  bool graph_main_halo_ = false;
  // A defined table filters pairs once during graph or dense-list
  // assembly. The model device is fixed for the lifetime of the table.
  torch::Tensor pair_exclude_table_;
  // Host copy of the same table. The graph route folds the exclusion into the
  // per-edge assembly predicate, so an excluded edge is never allocated; that
  // predicate runs on the host, before the payload reaches the model device.
  std::vector<int> pair_exclude_host_;
  // Destination-grouped skin topology, rebuilt only when the host rebuilds its
  // neighbor list.
  deepmd::SkinTopology skin_topology_;
  // Whether the compiled graph lower reads the source-major permutation.
  bool graph_reads_source_csr_ = false;
  std::unique_ptr<deepmd::ptexpt::TempFile> with_comm_tempfile_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> with_comm_loader;
  // The charge/spin condition a compressed descriptor folded into the
  // constants of its lower, re-runnable so that a condition chosen at runtime
  // can be served.  Null for an uncompressed model, which reads its condition
  // as an ordinary input and needs no rebuild.
  std::unique_ptr<deepmd::ptexpt::ChargeStateFold> charge_state_fold_;

  /**
   * @brief Multi-frame loop for standalone compute (no nlist).
   */
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_nframes(ENERGYVTYPE& ener,
                       std::vector<VALUETYPE>& force,
                       std::vector<VALUETYPE>& virial,
                       std::vector<VALUETYPE>& atom_energy,
                       std::vector<VALUETYPE>& atom_virial,
                       const int nframes,
                       const std::vector<VALUETYPE>& coord,
                       const std::vector<int>& atype,
                       const std::vector<VALUETYPE>& box,
                       const std::vector<VALUETYPE>& fparam,
                       const std::vector<VALUETYPE>& aparam,
                       const std::vector<double>& charge_spin,
                       const bool atomic);

  /**
   * @brief Mixed-type compute implementation (loops over frames).
   */
  template <typename VALUETYPE>
  void compute_mixed_type_impl(std::vector<double>& ener,
                               std::vector<VALUETYPE>& force,
                               std::vector<VALUETYPE>& virial,
                               std::vector<VALUETYPE>& atom_energy,
                               std::vector<VALUETYPE>& atom_virial,
                               const int& nframes,
                               const std::vector<VALUETYPE>& coord,
                               const std::vector<int>& atype,
                               const std::vector<VALUETYPE>& box,
                               const std::vector<VALUETYPE>& fparam,
                               const std::vector<VALUETYPE>& aparam,
                               const std::vector<double>& charge_spin,
                               const bool atomic);

  // Graph programs share the topology and condition prefix. A distributed
  // message-passing program also reads the host communication tensors.
  std::vector<torch::Tensor> run_model_graph(
      const GraphTensorPack& graph,
      const torch::Tensor& fparam,
      const torch::Tensor& aparam,
      const torch::Tensor& charge_spin,
      const torch::Tensor& coord,
      const std::vector<double>& box,
      const std::vector<at::Tensor>& comm = {});

  // Whole-frame models constrain the cell and the partition of the frame.
  void check_frame_domain(const std::vector<double>& box,
                          int ghosts = 0,
                          int ranks = 1) const;

  /**
   * @brief Check the cell given to a model with a long-range module.
   *
   * @param[in] box The row-major cell of a periodic frame, nine values, or
   * empty for a non-periodic one, which every long-range module serves; a
   * cell requires a module that serves periodic systems.
   */
  void check_long_range_box(const std::vector<double>& box) const;
};

}  // namespace deepmd

#endif  // BUILD_PT_EXPT
#endif  // BUILD_PYTORCH
