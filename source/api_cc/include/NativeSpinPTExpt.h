// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#ifdef BUILD_PYTORCH
// The AOTInductor package loader header is absent on some platforms (e.g.
// macOS x86_64); the native-spin compact backend is compiled out there.
#if __has_include(<torch/csrc/inductor/aoti_package/model_package_loader.h>)
#define BUILD_PT_EXPT_NATIVE_SPIN 1
#else
#define BUILD_PT_EXPT_NATIVE_SPIN 0
#endif

#if BUILD_PT_EXPT_NATIVE_SPIN

#include <torch/torch.h>

#include <mutex>

#include "DeepSpin.h"
#include "graph_assembly.h"

namespace deepmd::ptexpt {
class ModelPackage;
struct CanonicalInputs;
struct CanonicalRequest;
class ChargeStateFold;
class GlobalAtomCount;
class CanonicalExecution;
class CanonicalPlanner;
struct HaloTensors;
}  // namespace deepmd::ptexpt

namespace torch::inductor {
class AOTIModelPackageLoader;
}

namespace deepmd {

/**
 * @brief PyTorch Exportable (AOTInductor .pt2) backend for the native spin
 * scheme.
 *
 * Native spin treats the magnetic moment as an equivariant descriptor input:
 * there are no virtual atoms and no atom doubling, so a node of the neighbor
 * graph is exactly one atom and the magnetic force is a per-node output next
 * to the conservative force. The scheme, declared by the archive as
 * ``spin_scheme == "native"``, is what selects this class; the lower-forward
 * schema the artifact was frozen with is an internal branch of it.
 *
 * Two schemas are served, both owned by
 * ``deepmd.pt_expt.model.native_spin_model.NativeSpinEnergyModel``:
 *
 * - ``lower_input_kind == "graph"``, the general NeighborGraph ABI
 *   (``forward_lower_graph_exportable``): the ten topology tensors, the
 *   per-node moment at positional index 10, then the conditional tail of
 *   frame parameter, atomic parameter and charge/spin condition, and the
 *   communicator and border plan of a model with further message-passing
 *   blocks. Any graph-lower descriptor can be frozen this way.
 * - ``lower_input_kind == "dpa_canonical"``, the compact deployment ABI
 *   (``forward_lower_canonical_graph_exportable``): the eight dual-CSR graph
 *   tensors -- source words of four or eight bytes, int64 row pointers and
 *   positions, and float32 edge vectors -- and the moment at positional
 *   index 8, then the charge/spin condition of a model that reads it as an
 *   input and the communicator and border plan of a model with further
 *   message-passing blocks.
 *
 * Three entry points share the selected forward:
 *
 * - the standalone host ``computew`` (builds its own neighbor list),
 * - the LAMMPS host ``computew`` (consumes an ``InputNlist``),
 * - :meth:`compute_canonical_graph_gpu`, which takes an already device-resident
 *   graph and moment and writes its outputs device-to-device. Device residency
 *   is what the compact ABI exists for, so that entry point requires it.
 *
 * A single rank folds ghost neighbours onto their local owners, so the graph
 * carries ``nloc`` nodes. Domain decomposition keeps the extended
 * local-plus-ghost node set instead, so ghost force and magnetic force rows
 * survive to be folded onto their owners by LAMMPS reverse communication. A
 * descriptor of several message-passing blocks refreshes the features of the
 * ghost nodes before each block through the halo exchange that either ABI
 * takes as an input.
 **/
class NativeSpinPTExpt : public DeepSpinBackend, public ModelCitations {
 public:
  NativeSpinPTExpt();
  ~NativeSpinPTExpt() override;
  NativeSpinPTExpt(const std::string& model,
                   const int& gpu_rank = 0,
                   const std::string& file_content = "");
  /**
   * @brief Load a native-spin .pt2 archive frozen with either graph schema.
   * @param[in] model Path of the .pt2 model file.
   * @param[in] gpu_rank The GPU rank.
   * @param[in] file_content Unsupported for .pt2; must be empty.
   **/
  void init(const std::string& model,
            const int& gpu_rank = 0,
            const std::string& file_content = "") override;

  double cutoff() const override {
    assert(inited);
    return rcut;
  };
  int numb_types() const override {
    assert(inited);
    return ntypes;
  };
  int numb_types_spin() const override {
    assert(inited);
    return ntypes_spin;
  };
  int dim_fparam() const override {
    assert(inited);
    return dfparam;
  };
  int dim_aparam() const override {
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
  void get_type_map(std::string& type_map) override;
  bool is_aparam_nall() const override { return false; };
  bool has_default_fparam() const override {
    assert(inited);
    return has_default_fparam_;
  };
  std::vector<bool> get_use_spin() const override {
    assert(inited);
    return use_spin_;
  };

  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const bool atomic) override;

  // Charge/spin-aware overloads.  This backend serves the condition in force
  // rather than marshalling one per call, so a condition named here is
  // checked against that state and rejected when it names another; the
  // inherited defaults would drop it without a word.  An empty condition
  // selects the state in force.
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
                const std::vector<int>& atype,
                const std::vector<double>& box,
                const std::vector<double>& fparam,
                const std::vector<double>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<float>& force,
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;
  void computew(std::vector<double>& ener,
                std::vector<double>& force,
                std::vector<double>& force_mag,
                std::vector<double>& virial,
                std::vector<double>& atom_energy,
                std::vector<double>& atom_virial,
                const std::vector<double>& coord,
                const std::vector<double>& spin,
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
                std::vector<float>& force_mag,
                std::vector<float>& virial,
                std::vector<float>& atom_energy,
                std::vector<float>& atom_virial,
                const std::vector<float>& coord,
                const std::vector<float>& spin,
                const std::vector<int>& atype,
                const std::vector<float>& box,
                const int nghost,
                const InputNlist& inlist,
                const int& ago,
                const std::vector<float>& fparam,
                const std::vector<float>& aparam,
                const std::vector<double>& charge_spin,
                const bool atomic) override;

  /**
   * @brief Fully device-resident inference on a compact canonical graph.
   *
   * All pointers reference accelerator memory on the model device and every
   * output is written device-to-device. ``edge_storage`` is the allocated edge
   * capacity; the physical edge count is the last entry of
   * ``d_destination_row_ptr`` and the tail beyond it is ignored by the
   * artifact.
   *
   * @param[out] d_atom_energy Per-atom energy, GPU [nloc].
   * @param[out] d_force Per-node force, GPU [nall_nodes * 3] row-major.
   * @param[out] d_force_mag Per-node magnetic force, GPU [nall_nodes * 3]
   *   row-major.
   * @param[out] d_virial Virial of the graph, GPU [9], or null when it is not
   *   requested.
   * @param[out] d_atom_virial Per-node virial, GPU [nall_nodes * 9] row-major,
   *   or null when the per-atom virial is not requested.
   * @param[in] d_atype Per-node atom types, GPU [nall_nodes].
   * @param[in] d_source Source-node index per edge, GPU [edge_storage].
   * @param[in] d_edge_vec Destination-major edge vectors, GPU
   *   [edge_storage * 3].
   * @param[in] d_destination_row_ptr Destination CSR offsets, GPU
   *   [nall_nodes + 1].
   * @param[in] d_source_row_ptr Source CSR offsets, GPU [nall_nodes + 1].
   *   Read only for the per-atom virial; may be null, together with
   *   ``d_source_order``, when ``d_atom_virial`` is null.
   * @param[in] d_source_order Source-grouped edge positions, GPU
   *   [edge_storage].
   * @param[in] d_spin Per-node magnetic moment, GPU [nall_nodes * 3]
   *   row-major; ghost rows carry their owner's moment.
   * @param[in] world Caller communicator; see
   *   DeepSpin::compute_canonical_graph_gpu.
   * @param[in] halo Halo exchange of the node set; see
   *   DeepSpin::compute_canonical_graph_gpu.
   * @param[in] nloc Number of local atoms.
   * @param[in] nall_nodes Graph node count (local + ghost).
   * @param[in] edge_storage Allocated edge capacity.
   * @param[in] stream Caller stream; see DeepSpin::compute_canonical_graph_gpu.
   */
  void compute_canonical_graph_gpu(
      double* d_atom_energy,
      double* d_force,
      double* d_force_mag,
      double* d_virial,
      double* d_atom_virial,
      const std::int64_t* d_atype,
      const void* d_source,
      DP_CanonicalIndexWidth index_width,
      const float* d_edge_vec,
      const std::int64_t* d_destination_row_ptr,
      const std::int64_t* d_source_row_ptr,
      const std::int64_t* d_source_order,
      const float* d_spin,
      void* world,
      const DP_HaloExchange* halo,
      const std::int64_t nloc,
      const std::int64_t nall_nodes,
      const std::int64_t edge_storage,
      void* stream,
      const DP_CanonicalStep* step = nullptr) override;

  bool uses_canonical_graph_inference() const override;

  bool canonical_graph_requires_source_csr() const override;

  bool canonical_graph_requires_halo() const override;

  bool uses_native_spin_scheme() const override;

 private:
  friend class ptexpt::ModelPackage;
  friend struct ptexpt::CanonicalInputs;
  friend struct ptexpt::CanonicalRequest;
  void load_package(ptexpt::ModelPackage& package);

  /**
   * @brief Evaluate with a pre-built neighbor list (LAMMPS path).
   *
   * The caller supplies the extended coordinates, so the cell plays no part
   * here. Returns extended per-atom force and magnetic force so that LAMMPS
   * reverse communication folds the ghost rows onto their owners.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const int nghost,
               const InputNlist& lmp_list,
               const int& ago,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin,
               const bool atomic);
  /**
   * @brief Evaluate frames that arrive without a neighbor list.
   *
   * The inputs carry the frame count implicitly, in the length of the
   * coordinates; the outputs are the frames' results laid end to end. Every
   * frame brings its own cell and therefore its own ghost set, so they are
   * evaluated one at a time.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute(ENERGYVTYPE& ener,
               std::vector<VALUETYPE>& force,
               std::vector<VALUETYPE>& force_mag,
               std::vector<VALUETYPE>& virial,
               std::vector<VALUETYPE>& atom_energy,
               std::vector<VALUETYPE>& atom_virial,
               const std::vector<VALUETYPE>& coord,
               const std::vector<VALUETYPE>& spin,
               const std::vector<int>& atype,
               const std::vector<VALUETYPE>& box,
               const std::vector<VALUETYPE>& fparam,
               const std::vector<VALUETYPE>& aparam,
               const std::vector<double>& charge_spin,
               const bool atomic);

  /**
   * @brief Whether a call may name the charge state it wants served.
   *
   * The two artifacts this class serves carry the condition differently. An
   * uncompressed one keeps it in the argument list of its compiled forward,
   * where a state reaches the evaluation that names it. A compressed one
   * folds it into frozen tables, which are rebuilt by ``set_charge_spin``
   * and stand for the whole run, so a call can only restate what they hold.
   * The width of the forward's argument tells the two apart.
   **/
  bool reads_charge_spin_per_call() const { return dchgspin > 0; }

  /**
   * @brief Evaluate one frame: build a neighbor list, then fold ghost
   * contributions back onto their local owners.
   **/
  template <typename VALUETYPE, typename ENERGYVTYPE>
  void compute_frame(ENERGYVTYPE& ener,
                     std::vector<VALUETYPE>& force,
                     std::vector<VALUETYPE>& force_mag,
                     std::vector<VALUETYPE>& virial,
                     std::vector<VALUETYPE>& atom_energy,
                     std::vector<VALUETYPE>& atom_virial,
                     const std::vector<VALUETYPE>& coord,
                     const std::vector<VALUETYPE>& spin,
                     const std::vector<int>& atype,
                     const std::vector<VALUETYPE>& box,
                     const std::vector<VALUETYPE>& fparam,
                     const std::vector<VALUETYPE>& aparam,
                     const std::vector<double>& charge_spin,
                     const bool atomic);

  /**
   * @brief Run the NeighborGraph native-spin forward.
   *
   * Positional order: the ten NeighborGraph tensors, the per-node moment at
   * index 10, then the conditional tail -- the frame parameter, the atomic
   * parameter and the charge/spin condition, each present only when the model
   * declares a non-zero width -- and, for a model with further
   * message-passing blocks, the communicator ``world`` and the halo exchange
   * of the node set.
   */
  std::vector<torch::Tensor> run_model_graph(const GraphTensorPack& graph,
                                             const torch::Tensor& spin,
                                             const torch::Tensor& fparam,
                                             const torch::Tensor& aparam,
                                             const torch::Tensor& charge_spin,
                                             const void* world,
                                             const ptexpt::HaloTensors& halo);

  /**
   * @brief Evaluate a destination-grouped host graph on the model device.
   *
   * @param[in] graph Graph with the model exclusions and cutoff applied.
   * @param[in] node_count Number of graph nodes.
   * @param[in] nloc Number of owned nodes, the prefix of the node axis.
   * @param[in] spin Per-node moment, shape ``(node_count, 3)``.
   * @param[in] fparam Frame parameter, ``dim_fparam`` values, or empty when
   *   the model carries a default or declares no width.
   * @param[in] aparam Atomic parameter, ``nloc * dim_aparam`` values, or empty
   *   when the model declares no width.
   * @param[in] charge_spin Optional charge and spin multiplicity.
   * @param[in] atomic Whether atomic energy and virial are requested.
   * @param[in] world Communicator of the ranks a decomposed system spans, or
   *   null; the lower of a model with further message-passing blocks reads
   *   it with ``halo``.
   * @param[in] halo Halo exchange of the node set for that lower, or null
   *   for a node set without halo nodes.
   */
  template <typename T>
  std::map<std::string, torch::Tensor> run_graph_payload(
      const GraphTensorPack& graph,
      const std::int64_t node_count,
      const std::int64_t nloc,
      const torch::Tensor& spin,
      const std::vector<T>& fparam,
      const std::vector<T>& aparam,
      const std::vector<double>& charge_spin,
      bool atomic,
      const void* world = nullptr,
      const ptexpt::HaloTensors* halo = nullptr);

  bool inited;
  // Every width below is a property of the loaded archive.  They read as zero
  // until ``init`` has run, so that a query on an uninitialised backend
  // answers "none" rather than whatever the allocation happened to hold.
  int ntypes = 0;
  int ntypes_spin = 0;
  int dfparam = 0;
  int daparam = 0;
  // Conditioning width of the compiled forward's argument list.  Zero for a
  // model that carries no condition, and also for a compressed one, whose
  // condition lives in frozen tables rather than in an input.  Every gate that
  // decides whether to hand the forward a condition tensor reads this.
  int dchgspin = 0;
  // Width of a charge state this model can be given; see ``dim_chg_spin()``.
  int settable_chgspin = 0;
  bool has_default_fparam_;
  std::vector<double> default_fparam_;
  // The condition served by every forward pass that is not given one
  // explicitly, initialised from the archive and replaced by
  // ``set_charge_spin``.
  std::vector<double> default_chg_spin_;
  std::unique_ptr<ptexpt::GlobalAtomCount> global_count_;
  /** Half-open row range of each charge-state value, from the archive. */
  std::vector<std::pair<double, double> > chg_spin_table_ranges_;
  double rcut;
  int gpu_id;
  bool gpu_enabled;
  // Which of the two schemas the loaded artifact declares: the compact
  // dual-CSR ABI when true, the general NeighborGraph ABI when false.
  bool canonical_abi_ = false;
  // Whether the compact lower reads the source CSR on every evaluation rather
  // than only for the per-atom virial.
  bool canonical_requires_source_csr_ = false;
  // Whether the compact lower reads the reverse of every edge, which a
  // single-domain neighbor list then has to hold.
  bool canonical_requires_reciprocal_ = false;
  // Two-entry source CSR placeholders that decline the per-atom virial.
  at::Tensor source_row_placeholder_;
  at::Tensor source_order_placeholder_;
  // Edge-vector precision the NeighborGraph artifact was traced with, read
  // from the ``graph_edge_dtype`` metadata field. The compact ABI is float32
  // by definition and validates that at load.
  bool graph_edge_fp32_ = false;
  // Whether the primary graph program reads the halo send list and swaps.
  bool graph_main_halo_ = false;
  // Whether the NeighborGraph program reads the source-major permutation.
  bool graph_reads_source_csr_ = false;
  std::vector<bool> use_spin_;
  std::vector<std::string> type_map;
  std::vector<std::string> output_keys;  // sorted internal output key names
  // Device-resident (ntypes+1)^2 model-level pair-type keep table, uploaded
  // once in ``init`` from the ``pair_exclude_types`` metadata field. An
  // UNDEFINED tensor means no exclusion. Exclusion belongs to the graph build:
  // the ingestion seam applies it exactly once and the exported lower consumes
  // a pre-excluded payload.
  torch::Tensor pair_exclude_table_;
  std::vector<int> pair_exclude_host_;
  // A rebuild fixes both node counts and the skin topology. Only a compact
  // CUDA program consumes the skin directly on the model device.
  SkinTopology skin_topology_;
  at::Tensor node_count_tensor_, owned_count_tensor_;
  at::Tensor edge_index_tensor, edge_index_ext_tensor;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
  // The charge/spin condition of the device-resident evaluations of a compact
  // lower that reads it as an input, on the model device, which a replay reads
  // again and ``set_charge_spin`` rewrites in place; undefined otherwise.
  torch::Tensor canonical_charge_spin_;
  // CUDA-graph replay of repeated device-resident canonical evaluations,
  // declared after the loader and the condition so that the graph is released
  // before the constants and the condition it reads.
  std::int64_t condition_generation_ = 0;
  std::unique_ptr<ptexpt::CanonicalPlanner> planner_;
  std::unique_ptr<deepmd::ptexpt::CanonicalExecution> canonical_execution_;
  // Serializes the runs of the model, which runs on a single-threaded runner,
  // the device-resident entry point, whose replay of canonical evaluations
  // keeps its graph across calls, and the replacement of the constants. The
  // mutex is recursive because a replayed evaluation enters the runner again.
  mutable std::recursive_mutex evaluation_mutex_;
  // The charge/spin condition a compressed descriptor folded into the
  // constants of its lower, re-runnable so that a condition chosen at runtime
  // can be served.  Null for an uncompressed model, which reads its condition
  // as an ordinary input and needs no rebuild.
  std::unique_ptr<deepmd::ptexpt::ChargeStateFold> charge_state_fold_;
};

}  // namespace deepmd

#endif  // BUILD_PT_EXPT_NATIVE_SPIN
#endif  // BUILD_PYTORCH
