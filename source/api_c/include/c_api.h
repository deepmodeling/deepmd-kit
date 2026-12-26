// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "canonical_graph.h"
#ifdef __cplusplus
extern "C" {
#else
// for C99
#include <stdbool.h>
#endif

/** @file */

/** C API version. Bumped whenever the API is changed.
 * @since API version 22
 */
#define DP_C_API_VERSION 33

/**
 * @brief Neighbor list.
 */
typedef struct DP_Nlist DP_Nlist;

/**
 * @brief Create a new neighbor list.
 * @param[in] inum_ Number of core region atoms
 * @param[in] Array stores the core region atom's index
 * @param[in] Array stores the core region atom's neighbor atom number
 * @param[in] Array stores the core region atom's neighbor index
 * @returns A pointer to the neighbor list.
 **/
extern DP_Nlist* DP_NewNlist(int inum_,
                             int* ilist_,
                             int* numneigh_,
                             int** firstneigh_);
/**
 * @brief Create a new neighbor list with communication capabilities.
 * @details This function extends DP_NewNlist by adding support for parallel
 * communication, allowing the neighbor list to be used in distributed
 * environments.
 * @param[in] inum_ Number of core region atoms.
 * @param[in] ilist_ Array storing the core region atom's index.
 * @param[in] numneigh_ Array storing the core region atom's neighbor atom
 * number.
 * @param[in] firstneigh_ Array storing the core region atom's neighbor index.
 * @param[in] nswap Number of swaps to be performed in communication.
 * @param[in] sendnum Array storing the number of atoms to send for each swap.
 * @param[in] recvnum Array storing the number of atoms to receive for each
 * swap.
 * @param[in] firstrecv Index of the first receive operation for each swap.
 * @param[in] sendlist List of atoms to be sent for each swap.
 * @param[in] sendproc Array of processor IDs to send atoms to for each swap.
 * @param[in] recvproc Array of processor IDs from which atoms are received for
 * each swap.
 * @param[in] world Pointer to the MPI communicator or similar communication
 * world used for the operation.
 * @param[in] nprocs Number of MPI ranks (1 = single-rank).  Used by
 * ``DeepPotPTExpt`` / ``DeepSpinPTExpt`` to choose between the regular
 * and with-comm artifacts.  Defaults to 1 if not supplied.
 * @returns A pointer to the initialized neighbor list with communication
 * capabilities.
 */
extern DP_Nlist* DP_NewNlist_comm(int inum_,
                                  int* ilist_,
                                  int* numneigh_,
                                  int** firstneigh_,
                                  int nswap,
                                  int* sendnum,
                                  int* recvnum,
                                  int* firstrecv,
                                  int** sendlist,
                                  int* sendproc,
                                  int* recvproc,
                                  void* world,
                                  int nprocs);

/**
 * @brief Set mask for a neighbor list.
 *
 * @param nl Neighbor list.
 * @param mask mask.
 * @since API version 23
 *
 **/
extern void DP_NlistSetMask(DP_Nlist* nl, int mask);

/**
 * @brief Set mapping for a neighbor list.
 *
 * @param nl Neighbor list.
 * @param mapping mapping from all atoms to real atoms, in size nall.
 * @since API version 25
 *
 **/
extern void DP_NlistSetMapping(DP_Nlist* nl, int* mapping);

/**
 * @brief Delete a neighbor list.
 *
 * @param nl Neighbor list to delete.
 *
 **/
extern void DP_DeleteNlist(DP_Nlist* nl);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dp The neighbor list to use.
 * @return const char* error message.
 */
const char* DP_NlistCheckOK(DP_Nlist* dp);

/**
 * @brief The deep potential base model.
 * @since API version 24
 **/
typedef struct DP_DeepBaseModel DP_DeepBaseModel;

/**
 * @brief Delete a Deep Potential Base Model.
 *
 * @param dp Deep Potential Base Model to delete.
 * @since API version 24
 */
extern void DP_DeleteDeepBaseModel(DP_DeepBaseModel* dp);

/**
 * @brief The deep potential base model deviation.
 * @since API version 24
 **/
typedef struct DP_DeepBaseModelDevi DP_DeepBaseModelDevi;

/**
 * @brief Delete a Deep Potential Base Model Deviation.
 *
 * @param dp Deep Potential Base Model Deviation to delete.
 * @since API version 24
 */
extern void DP_DeleteDeepBaseModelDevi(DP_DeepBaseModelDevi* dp);

/**
 * @brief The deep potential.
 **/
typedef struct DP_DeepPot DP_DeepPot;

/**
 * @brief DP constructor with initialization.
 * @param[in] c_model The name of the frozen model file.
 * @returns A pointer to the deep potential.
 **/
extern DP_DeepPot* DP_NewDeepPot(const char* c_model);

/**
 * @brief DP constructor with initialization.
 *
 * @param c_model The name of the frozen model file.
 * @param gpu_rank The rank of the GPU.
 * @param c_file_content Broken implementation. Use
 * DP_NewDeepPotWithParam2 instead.
 * @return DP_DeepPot* A pointer to the deep potential.
 */
extern DP_DeepPot* DP_NewDeepPotWithParam(const char* c_model,
                                          const int gpu_rank,
                                          const char* c_file_content);

/**
 * @brief DP constructor with initialization.
 * @version 2
 * @param c_model The name of the frozen model file.
 * @param gpu_rank The rank of the GPU.
 * @param c_file_content The content of the model file.
 * @param size_file_content The size of the model file.
 * @return DP_DeepPot* A pointer to the deep potential.
 */
extern DP_DeepPot* DP_NewDeepPotWithParam2(const char* c_model,
                                           const int gpu_rank,
                                           const char* c_file_content,
                                           const int size_file_content);

/**
 * @brief Delete a Deep Potential.
 *
 * @param dp Deep Potential to delete.
 */
extern void DP_DeleteDeepPot(DP_DeepPot* dp);

/**
 * @brief The deep potential spin model.
 * @since API version 24
 **/
typedef struct DP_DeepSpin DP_DeepSpin;

/**
 * @brief DP constructor with initialization.
 * @param[in] c_model The name of the frozen model file.
 * @returns A pointer to the deep potential spin model.
 * @since API version 24
 **/
extern DP_DeepSpin* DP_NewDeepSpin(const char* c_model);

/**
 * @brief DP constructor with initialization.
 * @version 2
 * @param c_model The name of the frozen model file.
 * @param gpu_rank The rank of the GPU.
 * @param c_file_content The content of the model file.
 * @param size_file_content The size of the model file.
 * @return DP_DeepSpin* A pointer to the deep potential spin model.
 * @since API version 24
 */
extern DP_DeepSpin* DP_NewDeepSpinWithParam2(const char* c_model,
                                             const int gpu_rank,
                                             const char* c_file_content,
                                             const int size_file_content);

/**
 * @brief Delete a Deep Potential Spin Model.
 *
 * @param dp Deep Potential Spin Model to delete.
 * @since API version 24
 */
extern void DP_DeleteDeepSpin(DP_DeepSpin* dp);

// deprecated interface version1
/**
 * @brief Evaluate the energy, force and virial by using a DP. (double version)
 * @attention The number of frames is assumed to be 1.
 * @param[in] dp The DP to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotCompute(DP_DeepPot* dp,
                              const int natom,
                              const double* coord,
                              const int* atype,
                              const double* cell,
                              double* energy,
                              double* force,
                              double* virial,
                              double* atomic_energy,
                              double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP. (float version)
 * @attention The number of frames is assumed to be 1.
 * @param[in] dp The DP to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputef(DP_DeepPot* dp,
                               const int natom,
                               const float* coord,
                               const int* atype,
                               const float* cell,
                               double* energy,
                               float* force,
                               float* virial,
                               float* atomic_energy,
                               float* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the neighbor
 *list. (double version)
 * @attention The number of frames is assumed to be 1.
 * @param[in] dp The DP to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputeNList(DP_DeepPot* dp,
                                   const int natom,
                                   const double* coord,
                                   const int* atype,
                                   const double* cell,
                                   const int nghost,
                                   const DP_Nlist* nlist,
                                   const int ago,
                                   double* energy,
                                   double* force,
                                   double* virial,
                                   double* atomic_energy,
                                   double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the neighbor
 *list. (float version)
 * @attention The number of frames is assumed to be 1.
 * @param[in] dp The DP to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputeNListf(DP_DeepPot* dp,
                                    const int natom,
                                    const float* coord,
                                    const int* atype,
                                    const float* cell,
                                    const int nghost,
                                    const DP_Nlist* nlist,
                                    const int ago,
                                    double* energy,
                                    float* force,
                                    float* virial,
                                    float* atomic_energy,
                                    float* atomic_virial);

/**
 * @brief Evaluate a device-resident edge graph with FP64 edge vectors.
 *
 * All ``d_*`` pointers reference accelerator memory on the model device.
 * Frame and atomic parameters are host-resident arrays; pass NULL with size 0
 * to use the model defaults.
 *
 * @param[in] dp The DP to use.
 * @param[out] d_atom_energy Per-local-atom energy, shape ``(nloc)``.
 * @param[out] d_force Per-node force, shape ``(nall_nodes, 3)``.
 * @param[out] d_atom_virial Per-node virial, shape ``(nall_nodes, 9)``.
 * @param[in] d_coord Per-node coordinates, shape ``(nall_nodes, 3)``.
 * @param[in] d_atype Per-node atom types, shape ``(nall_nodes)``.
 * @param[in] d_edge_index Destination-major ``[source, destination]`` edges,
 * shape ``(2, nedge)``.
 * @param[in] d_edge_vec Edge vectors, shape ``(nedge, 3)``.
 * @param[in] nloc Number of owned local nodes.
 * @param[in] nedge Number of physical edges.
 * @param[in] fparam Host frame parameters.
 * @param[in] fparam_size Number of values in ``fparam``.
 * @param[in] aparam Host per-atom parameters.
 * @param[in] aparam_size Number of values in ``aparam``.
 * @param[in] nall_nodes Total local-plus-halo node count.
 * @param[in] comm_nlist Communication metadata, or NULL.
 * @since API version 28
 */
extern void DP_DeepPotComputeEdgesGPU(DP_DeepPot* dp,
                                      double* d_atom_energy,
                                      double* d_force,
                                      double* d_atom_virial,
                                      const double* d_coord,
                                      const int* d_atype,
                                      const int* d_edge_index,
                                      const double* d_edge_vec,
                                      int nloc,
                                      int nedge,
                                      const double* fparam,
                                      int64_t fparam_size,
                                      const double* aparam,
                                      int64_t aparam_size,
                                      int nall_nodes,
                                      const DP_Nlist* comm_nlist);

/**
 * @brief Evaluate a device-resident edge graph with FP32 edge vectors.
 *
 * The pointer and shape contract matches DP_DeepPotComputeEdgesGPU.
 *
 * @since API version 28
 */
extern void DP_DeepPotComputeEdgesGPUFloat32(DP_DeepPot* dp,
                                             double* d_atom_energy,
                                             double* d_force,
                                             double* d_atom_virial,
                                             const double* d_coord,
                                             const int* d_atype,
                                             const int* d_edge_index,
                                             const float* d_edge_vec,
                                             int nloc,
                                             int nedge,
                                             const double* fparam,
                                             int64_t fparam_size,
                                             const double* aparam,
                                             int64_t aparam_size,
                                             int nall_nodes,
                                             const DP_Nlist* comm_nlist);

/**
 * @brief Evaluate a compact canonical graph on the model device: the
 * device-resident inference of the DPA4 family, whose DPA4 archives and
 * compressed DPA4C archives are frozen with the compact canonical lower, as
 * are compressed DPA1 archives.
 *
 * @param[in] dp The DP to use.
 * @param[out] d_atom_energy Per-local-atom energy, shape ``(nloc)``.
 * @param[out] d_force Per-node force, shape ``(nall_nodes, 3)``.
 * @param[out] d_virial Virial of the graph, nine components, or NULL when it
 * is not requested.
 * @param[out] d_atom_virial Per-node virial, shape ``(nall_nodes, 9)``, or
 * NULL when the per-atom virial is not requested.
 * @param[in] d_atype Per-node atom types, shape ``(nall_nodes)``.
 * @param[in] d_source Source node per edge storage slot.
 * @param[in] index_width Width of each source index, four or eight bytes.
 * @param[in] d_edge_vec FP32 edge vectors, shape ``(edge_storage, 3)``.
 * @param[in] d_destination_row_ptr Destination CSR offsets.
 * @param[in] d_source_row_ptr Source CSR offsets. May be NULL together with
 * ``d_source_order`` and ``d_atom_virial`` unless
 * DP_DeepPotCanonicalGraphRequiresSourceCSR reports otherwise.
 * @param[in] d_source_order Source-grouped int64 edge storage positions.
 * @param[in] d_coord Node positions in the length unit of the model, shape
 * ``(nall_nodes, 3)``, in the order of ``d_atype``, or NULL. Only a model
 * with a long-range module (DP_DeepPotHasLongRange) reads them, and it
 * requires them; every other model ignores them.
 * @param[in] world Pointer to the MPI communicator of the caller (an
 * ``MPI_Comm``), as the ``world`` argument of DP_NewNlist_comm, when the
 * system spans several ranks, or NULL on a single rank. A model with a
 * long-range module evaluates a complete system: a single rank holds every
 * node of a non-periodic system (``nall_nodes == nloc``), and the halo nodes
 * of a periodic one are images of its owned nodes; on several ranks it
 * requires the communicator, reads the positions of the nodes each rank owns,
 * and is evaluated on every rank at every step, a rank without nodes included
 * (``nall_nodes``, ``nloc`` and ``edge_storage`` zero), whose buffers sized by
 * the nodes or by the edge storage may then be NULL. A model with further
 * message-passing blocks (DP_DeepPotCanonicalGraphRequiresHalo) exchanges the
 * features of halo nodes through it with the ranks of ``halo``. Every other
 * model ignores it. Overlapping distributed evaluations must use distinct
 * communicators, duplicated collectively by the caller in the same order on
 * every rank. Concurrent MPI calls require MPI_THREAD_MULTIPLE. Calls sharing
 * a communicator must be serialized in the same order on all ranks.
 * @param[in] halo The halo exchange of the node set, in host memory with its
 * send list on the model device, or NULL for a node set without halo nodes. A
 * model with further message-passing blocks reads features of the sources of
 * its edges, so a node set with halo nodes requires it: the model refreshes
 * the halo nodes from their owners before every block that reads them and
 * evaluates the owned nodes alone, that is the energies of the owned nodes,
 * the virial of the edges they own and the force of these edges on both of
 * their nodes, so that the forces on the halo nodes are the contributions of
 * this rank, which the caller folds onto their owners. Every rank of the
 * decomposition then calls the model at every step, a rank without owned
 * nodes included, and the messages travel on ``world``. Such a node set is
 * evaluated without replay, and the host waits for the stream once before
 * every swap with another rank. Every other model rejects a halo exchange.
 * @param[in] box The cell of a periodic system in host memory, nine values in
 * the length unit of the model, row-major with the lattice vectors as rows,
 * or NULL for a non-periodic system. A model with a long-range module that
 * serves periodic systems evaluates the system over the images of the cell,
 * one whose module serves none rejects a cell, and every other model ignores
 * it.
 * @param[in] nloc Number of owned local nodes.
 * @param[in] nall_nodes Total local-plus-halo node count.
 * @param[in] edge_storage Number of edge storage slots.
 * @param[in] stream Accelerator stream (``cudaStream_t``) of the model device
 * on which the inputs were produced and the outputs will be consumed; a
 * non-NULL stream requires a CUDA build. The evaluation is enqueued on it
 * without a synchronization of the stream. A graph without halo nodes is
 * captured into a CUDA graph on the second consecutive call with the same
 * buffers and extents and replayed while they stay the same, except where a
 * model with a long-range module receives a communicator. A model whose module
 * serves periodic systems copies the cell into memory of its own, which a
 * replay reads, and the mesh size of the cell counts as an extent: a call with
 * another cell than the previous call first waits for the earlier evaluations,
 * consecutive evaluations on different streams run in call order, and after the
 * mesh size changes, the model evaluates without replay for 64 calls, after
 * which the capture follows as for new extents. The host waits for the device
 * when capturing a graph. Releasing a graph after a change of buffers or
 * extents waits only for work on this model. DP_DeepPotSetChargeSpin waits
 * for the work in flight on the model device before it replaces the constants
 * and for the replacement before it returns, and the caller completes the work
 * on its stream before it deletes the model. NULL runs on the current stream of
 * the calling thread for the model device and waits for that stream before
 * returning. Models in different threads of one process evaluate concurrently,
 * and their captures and charge-state updates, which wait for the whole device,
 * take turns; CUDA work outside DeePMD-kit that waits for
 * the whole device while a capture is under way invalidates it, and the model
 * then evaluates without replay. The communicator-isolation requirement above
 * also applies to models evaluated by different threads.
 * @note Multi-block DPA4C requires a globally bidirectional neighbor graph:
 *       every u-to-v edge has a v-to-u edge with the opposite displacement,
 *       including periodic images. A domain need store only its owned
 *       destination rows; reciprocal rows may belong to another rank. The
 *       caller establishes this invariant when building or updating the graph.
 *       This zero-copy entry point does not sort or copy graph data to verify
 * it.
 * @note API versions 28 to 30 named this function
 *       DP_DeepPotComputeCanonicalGraphGPU, without ``d_virial``, ``d_coord``,
 *       ``world``, ``halo``, ``box`` and ``stream``; a binary built against
 *       that name fails to load rather than call a function of another
 *       argument list.
 * @since API version 32
 */
extern void DP_DPA4ComputeCanonicalGraphGPU2(
    DP_DeepPot* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const double* d_coord,
    void* world,
    const DP_HaloExchange* halo,
    const double* box,
    int64_t nloc,
    int64_t nall_nodes,
    int64_t edge_storage,
    void* stream);

/**
 * @brief Evaluate the canonical graph with stream-ordered engine callbacks.
 *
 * Unlike DP_DPA4ComputeCanonicalGraphGPU2, which reads only the seven
 * original swap fields, this entry point takes a fully initialized halo
 * plan. A non-null step replaces the force target and permits null energy
 * and virial targets. The step and its context live through this call.
 * The consumer borrows the outputs and enqueues its reads on the bound
 * execution stream before returning. A short-range engine step explicitly
 * bound to a collective force return can supply a halo even for a local
 * model. The consumer then reads only the owned rows. A per-atom virial
 * requires the caller to fold the ghost contributions instead.
 * @since API version 33
 */
extern void DP_DPA4ComputeCanonicalGraphGPUStep(
    DP_DeepPot* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const double* d_coord,
    void* world,
    const DP_HaloExchange* halo,
    const double* box,
    int64_t nloc,
    int64_t nall_nodes,
    int64_t edge_storage,
    void* stream,
    const DP_CanonicalStep* step);

/**
 * @brief API 31 canonical GPU evaluation without a halo exchange plan.
 *
 * The parameter order is preserved for existing binaries. A model that needs
 * halo exchange requires DP_DPA4ComputeCanonicalGraphGPU2.
 * @since API version 31
 */
extern void DP_DPA4ComputeCanonicalGraphGPU(
    DP_DeepPot* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const double* d_coord,
    void* world,
    const double* box,
    int64_t nloc,
    int64_t nall_nodes,
    int64_t edge_storage,
    void* stream);

/**
 * @brief Query whether the loaded artifact supports device-edge inference.
 * @since API version 28
 */
extern bool DP_DeepPotSupportsDeviceEdgeInference(DP_DeepPot* dp);

/**
 * @brief Query whether device edge vectors use FP32.
 * @since API version 28
 */
extern bool DP_DeepPotUsesFP32EdgeVectors(DP_DeepPot* dp);

/**
 * @brief Query whether the compact canonical graph ABI is active.
 * @since API version 28
 */
extern bool DP_DeepPotUsesCanonicalGraphInference(DP_DeepPot* dp);

/**
 * @brief Query whether every compact canonical evaluation reads the source
 * CSR, rather than only an evaluation that requests the per-atom virial.
 * @since API version 31
 */
extern bool DP_DeepPotCanonicalGraphRequiresSourceCSR(DP_DeepPot* dp);

/**
 * @brief Query whether a compact canonical evaluation of a node set with halo
 * nodes requires its halo exchange.
 *
 * A model with further message-passing blocks reads features of the sources
 * of its edges, which DP_DPA4ComputeCanonicalGraphGPU2 refreshes on the halo
 * nodes from their owners through the halo exchange of the node set.
 * @since API version 31
 */
extern bool DP_DeepPotCanonicalGraphRequiresHalo(DP_DeepPot* dp);

/**
 * @brief Query whether the model carries a long-range module.
 *
 * Such a module sums its interaction over every pair of atoms, and over the
 * images of the cell of a periodic system when it serves periodic systems, so
 * the model evaluates complete systems, and the device-resident entry
 * DP_DPA4ComputeCanonicalGraphGPU2 passes it the node positions, the cell and,
 * on several ranks, the communicator.
 * @since API version 31
 */
extern bool DP_DeepPotHasLongRange(DP_DeepPot* dp);

/**
 * @brief Evaluate the energy, force and virial by using a DP. (double version)
 * @version 2
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotCompute2(DP_DeepPot* dp,
                               const int nframes,
                               const int natom,
                               const double* coord,
                               const int* atype,
                               const double* cell,
                               const double* fparam,
                               const double* aparam,
                               double* energy,
                               double* force,
                               double* virial,
                               double* atomic_energy,
                               double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 * spin model. (double version)
 * @version 2
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force on each atom. The array should be
 * of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
extern void DP_DeepSpinCompute2(DP_DeepSpin* dp,
                                const int nframes,
                                const int natom,
                                const double* coord,
                                const double* spin,
                                const int* atype,
                                const double* cell,
                                const double* fparam,
                                const double* aparam,
                                double* energy,
                                double* force,
                                double* force_mag,
                                double* virial,
                                double* atomic_energy,
                                double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP. (float version)
 * @version 2
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputef2(DP_DeepPot* dp,
                                const int nframes,
                                const int natom,
                                const float* coord,
                                const int* atype,
                                const float* cell,
                                const float* fparam,
                                const float* aparam,
                                double* energy,
                                float* force,
                                float* virial,
                                float* atomic_energy,
                                float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 * spin model. (float version)
 * @version 2
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force on each atom. The array should be
 * of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
extern void DP_DeepSpinComputef2(DP_DeepSpin* dp,
                                 const int nframes,
                                 const int natom,
                                 const float* coord,
                                 const float* spin,
                                 const int* atype,
                                 const float* cell,
                                 const float* fparam,
                                 const float* aparam,
                                 double* energy,
                                 float* force,
                                 float* force_mag,
                                 float* virial,
                                 float* atomic_energy,
                                 float* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the neighbor
 *list. (double version)
 * @version 2
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputeNList2(DP_DeepPot* dp,
                                    const int nframes,
                                    const int natom,
                                    const double* coord,
                                    const int* atype,
                                    const double* cell,
                                    const int nghost,
                                    const DP_Nlist* nlist,
                                    const int ago,
                                    const double* fparam,
                                    const double* aparam,
                                    double* energy,
                                    double* force,
                                    double* virial,
                                    double* atomic_energy,
                                    double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model with the neighbor list. (double version)
 * @version 2
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force on each atom. The array should be
 * of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
extern void DP_DeepSpinComputeNList2(DP_DeepSpin* dp,
                                     const int nframes,
                                     const int natoms,
                                     const double* coord,
                                     const double* spin,
                                     const int* atype,
                                     const double* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     const double* fparam,
                                     const double* aparam,
                                     double* energy,
                                     double* force,
                                     double* force_mag,
                                     double* virial,
                                     double* atomic_energy,
                                     double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the neighbor
 *list. (float version)
 * @version 2
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputeNListf2(DP_DeepPot* dp,
                                     const int nframes,
                                     const int natom,
                                     const float* coord,
                                     const int* atype,
                                     const float* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     const float* fparam,
                                     const float* aparam,
                                     double* energy,
                                     float* force,
                                     float* virial,
                                     float* atomic_energy,
                                     float* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP. (double version,
 *with charge_spin)
 * @version 3
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes x
 *9. Pass NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy. The array should be of size nframes.
 * @param[out] force Output force. The array should be of size nframes x natoms
 *x 3.
 * @param[out] virial Output virial. The array should be of size nframes x 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *nframes x natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *nframes x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
extern void DP_DeepPotCompute3(DP_DeepPot* dp,
                               const int nframes,
                               const int natoms,
                               const double* coord,
                               const int* atype,
                               const double* cell,
                               const double* fparam,
                               const double* aparam,
                               const double* charge_spin,
                               double* energy,
                               double* force,
                               double* virial,
                               double* atomic_energy,
                               double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP. (float version,
 *with charge_spin)
 * @version 3
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes x
 *9. Pass NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy. The array should be of size nframes.
 * @param[out] force Output force. The array should be of size nframes x natoms
 *x 3.
 * @param[out] virial Output virial. The array should be of size nframes x 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *nframes x natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *nframes x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
extern void DP_DeepPotComputef3(DP_DeepPot* dp,
                                const int nframes,
                                const int natoms,
                                const float* coord,
                                const int* atype,
                                const float* cell,
                                const float* fparam,
                                const float* aparam,
                                const float* charge_spin,
                                double* energy,
                                float* force,
                                float* virial,
                                float* atomic_energy,
                                float* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the neighbor
 *list. (double version, with charge_spin)
 * @version 3
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes x
 *9. Pass NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy. The array should be of size nframes.
 * @param[out] force Output force. The array should be of size nframes x natoms
 *x 3.
 * @param[out] virial Output virial. The array should be of size nframes x 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *nframes x natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *nframes x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
extern void DP_DeepPotComputeNList3(DP_DeepPot* dp,
                                    const int nframes,
                                    const int natoms,
                                    const double* coord,
                                    const int* atype,
                                    const double* cell,
                                    const int nghost,
                                    const DP_Nlist* nlist,
                                    const int ago,
                                    const double* fparam,
                                    const double* aparam,
                                    const double* charge_spin,
                                    double* energy,
                                    double* force,
                                    double* virial,
                                    double* atomic_energy,
                                    double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the neighbor
 *list. (float version, with charge_spin)
 * @version 3
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes x
 *9. Pass NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy. The array should be of size nframes.
 * @param[out] force Output force. The array should be of size nframes x natoms
 *x 3.
 * @param[out] virial Output virial. The array should be of size nframes x 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *nframes x natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *nframes x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
extern void DP_DeepPotComputeNListf3(DP_DeepPot* dp,
                                     const int nframes,
                                     const int natoms,
                                     const float* coord,
                                     const int* atype,
                                     const float* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     const float* fparam,
                                     const float* aparam,
                                     const float* charge_spin,
                                     double* energy,
                                     float* force,
                                     float* virial,
                                     float* atomic_energy,
                                     float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model with the neighbor list. (float version)
 * @version 2
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force on each atom. The array should be
 * of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
extern void DP_DeepSpinComputeNListf2(DP_DeepSpin* dp,
                                      const int nframes,
                                      const int natoms,
                                      const float* coord,
                                      const float* spin,
                                      const int* atype,
                                      const float* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const float* fparam,
                                      const float* aparam,
                                      double* energy,
                                      float* force,
                                      float* force_mag,
                                      float* virial,
                                      float* atomic_energy,
                                      float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model. (double version, with charge_spin)
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] spin The spins of atoms. The array should be of size nframes x
 *natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes
 *x 9. Pass NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force. The array should be of size
 *natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
extern void DP_DeepSpinCompute3(DP_DeepSpin* dp,
                                const int nframes,
                                const int natoms,
                                const double* coord,
                                const double* spin,
                                const int* atype,
                                const double* cell,
                                const double* fparam,
                                const double* aparam,
                                const double* charge_spin,
                                double* energy,
                                double* force,
                                double* force_mag,
                                double* virial,
                                double* atomic_energy,
                                double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model. (float version, with charge_spin)
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] spin The spins of atoms. The array should be of size nframes x
 *natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes
 *x 9. Pass NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force. The array should be of size
 *natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
extern void DP_DeepSpinComputef3(DP_DeepSpin* dp,
                                 const int nframes,
                                 const int natoms,
                                 const float* coord,
                                 const float* spin,
                                 const int* atype,
                                 const float* cell,
                                 const float* fparam,
                                 const float* aparam,
                                 const float* charge_spin,
                                 double* energy,
                                 float* force,
                                 float* force_mag,
                                 float* virial,
                                 float* atomic_energy,
                                 float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model with the neighbor list. (double version, with charge_spin)
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] spin The spins of atoms. The array should be of size nframes x
 *natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes
 *x 9. Pass NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force. The array should be of size
 *natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
extern void DP_DeepSpinComputeNList3(DP_DeepSpin* dp,
                                     const int nframes,
                                     const int natoms,
                                     const double* coord,
                                     const double* spin,
                                     const int* atype,
                                     const double* cell,
                                     const int nghost,
                                     const DP_Nlist* nlist,
                                     const int ago,
                                     const double* fparam,
                                     const double* aparam,
                                     const double* charge_spin,
                                     double* energy,
                                     double* force,
                                     double* force_mag,
                                     double* virial,
                                     double* atomic_energy,
                                     double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model with the neighbor list. (float version, with charge_spin)
 * @param[in] dp The DP spin model to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size
 *nframes x natoms x 3.
 * @param[in] spin The spins of atoms. The array should be of size nframes x
 *natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size nframes
 *x 9. Pass NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] force_mag Output magnetic force. The array should be of size
 *natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
extern void DP_DeepSpinComputeNListf3(DP_DeepSpin* dp,
                                      const int nframes,
                                      const int natoms,
                                      const float* coord,
                                      const float* spin,
                                      const int* atype,
                                      const float* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const float* fparam,
                                      const float* aparam,
                                      const float* charge_spin,
                                      double* energy,
                                      float* force,
                                      float* force_mag,
                                      float* virial,
                                      float* atomic_energy,
                                      float* atomic_virial);

/**
 * @brief Evaluate a compact canonical graph on the model device with a DP spin
 * model: the device-resident inference of native-spin archives of the DPA4
 * family frozen with the compact canonical lower.
 *
 * @param[in] dp The DP spin model to use.
 * @param[out] d_atom_energy Per-local-atom energy, shape ``(nloc)``.
 * @param[out] d_force Per-node force, shape ``(nall_nodes, 3)``.
 * @param[out] d_force_mag Per-node magnetic force, shape ``(nall_nodes, 3)``.
 * @param[out] d_virial Virial of the graph, nine components, or NULL when it
 * is not requested.
 * @param[out] d_atom_virial Per-node virial, shape ``(nall_nodes, 9)``, or
 * NULL when the per-atom virial is not requested.
 * @param[in] d_atype Per-node atom types, shape ``(nall_nodes)``.
 * @param[in] d_source Source node per edge storage slot.
 * @param[in] index_width Width of each source index, four or eight bytes.
 * @param[in] d_edge_vec FP32 edge vectors, shape ``(edge_storage, 3)``.
 * @param[in] d_destination_row_ptr Destination CSR offsets.
 * @param[in] d_source_row_ptr Source CSR offsets. May be NULL together with
 * ``d_source_order`` and ``d_atom_virial`` unless
 * DP_DeepSpinCanonicalGraphRequiresSourceCSR reports otherwise.
 * @param[in] d_source_order Source-grouped int64 edge storage positions.
 * @param[in] d_spin FP32 per-node magnetic moment, shape ``(nall_nodes, 3)``;
 * halo rows carry their owner's moment.
 * @param[in] world Pointer to the MPI communicator of the caller (an
 * ``MPI_Comm``) when the system spans several ranks, or NULL on a single rank,
 * under the contract described for DP_DPA4ComputeCanonicalGraphGPU2.
 * @param[in] halo The halo exchange of the node set, or NULL for a node set
 * without halo nodes, under the contract described for
 * DP_DPA4ComputeCanonicalGraphGPU2; DP_DeepSpinCanonicalGraphRequiresHalo
 * reports whether the model reads it.
 * @param[in] nloc Number of owned local nodes.
 * @param[in] nall_nodes Total local-plus-halo node count.
 * @param[in] edge_storage Number of edge storage slots.
 * @param[in] stream Accelerator stream (``cudaStream_t``) of the model device
 * on which the inputs were produced and the outputs will be consumed, under
 * the contract described for DP_DPA4ComputeCanonicalGraphGPU2.
 * DP_DeepSpinSetChargeSpin waits for the work in flight on the model device
 * before it replaces the constants and for the replacement before it returns.
 * @note API version 30 named this function DP_DeepSpinComputeCanonicalGraphGPU,
 *       without ``d_virial``, ``world``, ``halo`` and ``stream``; a binary
 *       built against that name fails to load rather than call a function of
 *       another argument list.
 * @since API version 32
 */
extern void DP_DPA4SpinComputeCanonicalGraphGPU2(
    DP_DeepSpin* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_force_mag,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const float* d_spin,
    void* world,
    const DP_HaloExchange* halo,
    int64_t nloc,
    int64_t nall_nodes,
    int64_t edge_storage,
    void* stream);

/**
 * @brief Evaluate a canonical graph with spatial and magnetic force fields.
 *
 * The consumer receives both fields on the execution stream in that order.
 * The plan, callbacks and optional targets follow the ordinary step API.
 * A step with only mapped types populated uses the supplied force buffers
 * and retains the same species layout for trial evaluations.
 * @see DP_DPA4ComputeCanonicalGraphGPUStep
 * @since API version 33
 */
extern void DP_DPA4SpinComputeCanonicalGraphGPUStep(
    DP_DeepSpin* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_force_mag,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const float* d_spin,
    void* world,
    const DP_HaloExchange* halo,
    int64_t nloc,
    int64_t nall_nodes,
    int64_t edge_storage,
    void* stream,
    const DP_CanonicalStep* step);

/**
 * @brief API 31 canonical GPU evaluation without a halo exchange plan.
 *
 * The parameter order is preserved for existing binaries. A model that needs
 * halo exchange requires DP_DPA4SpinComputeCanonicalGraphGPU2.
 * @since API version 31
 */
extern void DP_DPA4SpinComputeCanonicalGraphGPU(
    DP_DeepSpin* dp,
    double* d_atom_energy,
    double* d_force,
    double* d_force_mag,
    double* d_virial,
    double* d_atom_virial,
    const int64_t* d_atype,
    const void* d_source,
    DP_CanonicalIndexWidth index_width,
    const float* d_edge_vec,
    const int64_t* d_destination_row_ptr,
    const int64_t* d_source_row_ptr,
    const int64_t* d_source_order,
    const float* d_spin,
    int64_t nloc,
    int64_t nall_nodes,
    int64_t edge_storage,
    void* stream);

/**
 * @brief Query whether the compact canonical graph ABI is active for a DP spin
 * model.
 * @since API version 30
 */
extern bool DP_DeepSpinUsesCanonicalGraphInference(DP_DeepSpin* dp);

/**
 * @brief Query whether every compact canonical evaluation of a DP spin model
 * reads the source CSR, as DP_DeepPotCanonicalGraphRequiresSourceCSR reports
 * for a DP.
 * @since API version 32
 */
extern bool DP_DeepSpinCanonicalGraphRequiresSourceCSR(DP_DeepSpin* dp);

/**
 * @brief Query whether a compact canonical evaluation of a node set with halo
 * nodes requires its halo exchange for a DP spin model, as
 * DP_DeepPotCanonicalGraphRequiresHalo does for a DP.
 * @since API version 31
 */
extern bool DP_DeepSpinCanonicalGraphRequiresHalo(DP_DeepSpin* dp);

/**
 * @brief Query whether a DP spin model is served under the native spin scheme
 * rather than the virtual-atom scheme.
 * @since API version 30
 */
extern bool DP_DeepSpinUsesNativeSpinScheme(DP_DeepSpin* dp);

/**
 * @brief Evaluate the energy, force and virial by using a DP with the mixed
 *type. (double version)
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain nframes x natoms
 *ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputeMixedType(DP_DeepPot* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const int* atype,
                                       const double* cell,
                                       const double* fparam,
                                       const double* aparam,
                                       double* energy,
                                       double* force,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial);
/**
 * @brief Evaluate the energy, force and virial by using a DP with the mixed
 *type. (float version)
 * @param[in] dp The DP to use.
 * @param[in] nframes The number of frames.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain nframes x natoms
 *ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 * natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotComputeMixedTypef(DP_DeepPot* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const int* atype,
                                        const float* cell,
                                        const float* fparam,
                                        const float* aparam,
                                        double* energy,
                                        float* force,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial);

/**
 * @brief The deep potential model deviation.
 **/
typedef struct DP_DeepPotModelDevi DP_DeepPotModelDevi;

/**
 * @brief DP model deviation constructor with initialization.
 * @param[in] c_models The array of the name of the frozen model file.
 * @param[in] nmodels The number of models.
 **/
extern DP_DeepPotModelDevi* DP_NewDeepPotModelDevi(const char** c_models,
                                                   int n_models);

/**
 * @brief DP model deviation constructor with initialization.
 *
 * @param[in] c_models The array of the name of the frozen model file.
 * @param[in] nmodels The number of models.
 * @param[in] gpu_rank The rank of the GPU.
 * @param[in] c_file_contents The contents of the model file.
 * @param[in] n_file_contents The number of the contents of the model file.
 * @param[in] size_file_contents The sizes of the contents of the model file.
 * @return DP_DeepPotModelDevi* A pointer to the deep potential model deviation.
 */
extern DP_DeepPotModelDevi* DP_NewDeepPotModelDeviWithParam(
    const char** c_model,
    const int n_models,
    const int gpu_rank,
    const char** c_file_contents,
    const int n_file_contents,
    const int* size_file_contents);

/**
 * @brief Delete a Deep Potential Model Deviation.
 *
 * @param dp Deep Potential to delete.
 */
extern void DP_DeleteDeepPotModelDevi(DP_DeepPotModelDevi* dp);

/**
 * @brief The deep potential spin model deviation.
 * @since API version 24
 **/
typedef struct DP_DeepSpinModelDevi DP_DeepSpinModelDevi;

/**
 * @brief DP spin model deviation constructor with initialization.
 * @param[in] c_models The array of the name of the frozen model file.
 * @param[in] nmodels The number of models.
 * @since API version 24
 **/
extern DP_DeepSpinModelDevi* DP_NewDeepSpinModelDevi(const char** c_models,
                                                     int n_models);

/**
 * @brief DP spin model deviation constructor with initialization.
 *
 * @param[in] c_models The array of the name of the frozen model file.
 * @param[in] nmodels The number of models.
 * @param[in] gpu_rank The rank of the GPU.
 * @param[in] c_file_contents The contents of the model file.
 * @param[in] n_file_contents The number of the contents of the model file.
 * @param[in] size_file_contents The sizes of the contents of the model file.
 * @return DP_DeepSpinModelDevi* A pointer to the deep potential model
 * deviation.
 * @since API version 24
 */
extern DP_DeepSpinModelDevi* DP_NewDeepSpinModelDeviWithParam(
    const char** c_model,
    const int n_models,
    const int gpu_rank,
    const char** c_file_contents,
    const int n_file_contents,
    const int* size_file_contents);

/**
 * @brief Delete a Deep Potential Spin Model Deviation.
 *
 * @param dp Deep Potential Spin Model to delete.
 * @since API version 24
 */
extern void DP_DeleteDeepSpinModelDevi(DP_DeepSpinModelDevi* dp);

// deprecated interface version1
/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (double version)
 * @param[in] dp The DP model deviation to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotModelDeviCompute(DP_DeepPotModelDevi* dp,
                                       const int natom,
                                       const double* coord,
                                       const int* atype,
                                       const double* cell,
                                       double* energy,
                                       double* force,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (float version)
 * @param[in] dp The DP model deviation to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotModelDeviComputef(DP_DeepPotModelDevi* dp,
                                        const int natom,
                                        const float* coord,
                                        const int* atype,
                                        const float* cell,
                                        double* energy,
                                        float* force,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (double version)
 * @version 2
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
void DP_DeepPotModelDeviCompute2(DP_DeepPotModelDevi* dp,
                                 const int nframes,
                                 const int natoms,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 const double* fparam,
                                 const double* aparam,
                                 double* energy,
                                 double* force,
                                 double* virial,
                                 double* atomic_energy,
                                 double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 * spin model deviation. (double version)
 * @version 2
 * @param[in] dp The DP spin model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
void DP_DeepSpinModelDeviCompute2(DP_DeepSpinModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const double* coord,
                                  const double* spin,
                                  const int* atype,
                                  const double* cell,
                                  const double* fparam,
                                  const double* aparam,
                                  double* energy,
                                  double* force,
                                  double* force_mag,
                                  double* virial,
                                  double* atomic_energy,
                                  double* atomic_virial);
/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (float version)
 * @version 2
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
void DP_DeepPotModelDeviComputef2(DP_DeepPotModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  const float* fparam,
                                  const float* aparam,
                                  double* energy,
                                  float* force,
                                  float* virial,
                                  float* atomic_energy,
                                  float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 * spin model deviation. (float version)
 * @version 2
 * @param[in] dp The DP spin model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
void DP_DeepSpinModelDeviComputef2(DP_DeepSpinModelDevi* dp,
                                   const int nframes,
                                   const int natoms,
                                   const float* coord,
                                   const float* spin,
                                   const int* atype,
                                   const float* cell,
                                   const float* fparam,
                                   const float* aparam,
                                   double* energy,
                                   float* force,
                                   float* force_mag,
                                   float* virial,
                                   float* atomic_energy,
                                   float* atomic_virial);

// deprecated interface version1
/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (double version)
 * @param[in] dp The DP model deviation to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotModelDeviComputeNList(DP_DeepPotModelDevi* dp,
                                            const int natom,
                                            const double* coord,
                                            const int* atype,
                                            const double* cell,
                                            const int nghost,
                                            const DP_Nlist* nlist,
                                            const int ago,
                                            double* energy,
                                            double* force,
                                            double* virial,
                                            double* atomic_energy,
                                            double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (float version)
 * @param[in] dp The DP model deviation to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepPotModelDeviComputeNListf(DP_DeepPotModelDevi* dp,
                                             const int natom,
                                             const float* coord,
                                             const int* atype,
                                             const float* cell,
                                             const int nghost,
                                             const DP_Nlist* nlist,
                                             const int ago,
                                             double* energy,
                                             float* force,
                                             float* virial,
                                             float* atomic_energy,
                                             float* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (double version)
 * @version 2
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
void DP_DeepPotModelDeviComputeNList2(DP_DeepPotModelDevi* dp,
                                      const int nframes,
                                      const int natoms,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const double* fparam,
                                      const double* aparam,
                                      double* energy,
                                      double* force,
                                      double* virial,
                                      double* atomic_energy,
                                      double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model deviation with neighbor list. (double version)
 * @version 2
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
void DP_DeepSpinModelDeviComputeNList2(DP_DeepSpinModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const double* spin,
                                       const int* atype,
                                       const double* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const double* fparam,
                                       const double* aparam,
                                       double* energy,
                                       double* force,
                                       double* force_mag,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial);

/**
 * @brief Evaluate the energy, force and virial by using a DP model deviation
 *with neighbor list. (float version)
 * @version 2
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energy.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_energy Output atomic energy. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
void DP_DeepPotModelDeviComputeNListf2(DP_DeepPotModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const float* fparam,
                                       const float* aparam,
                                       double* energy,
                                       float* force,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial);

/**
 * @brief Evaluate energy, force and virial with a DP model deviation.
 *(double version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only 1 is supported.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array should be
 *of size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy of all models.
 * @param[out] force Output force of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] virial Output virial of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energy of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virial of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
void DP_DeepPotModelDeviCompute3(DP_DeepPotModelDevi* dp,
                                 const int nframes,
                                 const int natoms,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 const double* fparam,
                                 const double* aparam,
                                 const double* charge_spin,
                                 double* energy,
                                 double* force,
                                 double* virial,
                                 double* atomic_energy,
                                 double* atomic_virial);

/**
 * @brief Evaluate energy, force and virial with a DP model deviation.
 *(float version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only 1 is supported.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array should be
 *of size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy of all models.
 * @param[out] force Output force of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] virial Output virial of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energy of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virial of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
void DP_DeepPotModelDeviComputef3(DP_DeepPotModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  const float* fparam,
                                  const float* aparam,
                                  const float* charge_spin,
                                  double* energy,
                                  float* force,
                                  float* virial,
                                  float* atomic_energy,
                                  float* atomic_virial);

/**
 * @brief Evaluate energy, force and virial with a DP model deviation and a
 *neighbor list. (double version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only 1 is supported.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array should be
 *of size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy of all models.
 * @param[out] force Output force of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] virial Output virial of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energy of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virial of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
void DP_DeepPotModelDeviComputeNList3(DP_DeepPotModelDevi* dp,
                                      const int nframes,
                                      const int natoms,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      const int ago,
                                      const double* fparam,
                                      const double* aparam,
                                      const double* charge_spin,
                                      double* energy,
                                      double* force,
                                      double* virial,
                                      double* atomic_energy,
                                      double* atomic_virial);

/**
 * @brief Evaluate energy, force and virial with a DP model deviation and a
 *neighbor list. (float version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only 1 is supported.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array should be
 *of size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energy of all models.
 * @param[out] force Output force of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] virial Output virial of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energy of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virial of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 27
 **/
void DP_DeepPotModelDeviComputeNListf3(DP_DeepPotModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const float* fparam,
                                       const float* aparam,
                                       const float* charge_spin,
                                       double* energy,
                                       float* force,
                                       float* virial,
                                       float* atomic_energy,
                                       float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model deviation with neighbor list. (float version)
 * @version 2
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 24
 **/
void DP_DeepSpinModelDeviComputeNListf2(DP_DeepSpinModelDevi* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const float* spin,
                                        const int* atype,
                                        const float* cell,
                                        const int nghost,
                                        const DP_Nlist* nlist,
                                        const int ago,
                                        const float* fparam,
                                        const float* aparam,
                                        double* energy,
                                        float* force,
                                        float* force_mag,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model deviation. (double version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
void DP_DeepSpinModelDeviCompute3(DP_DeepSpinModelDevi* dp,
                                  const int nframes,
                                  const int natoms,
                                  const double* coord,
                                  const double* spin,
                                  const int* atype,
                                  const double* cell,
                                  const double* fparam,
                                  const double* aparam,
                                  const double* charge_spin,
                                  double* energy,
                                  double* force,
                                  double* force_mag,
                                  double* virial,
                                  double* atomic_energy,
                                  double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model deviation. (float version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
void DP_DeepSpinModelDeviComputef3(DP_DeepSpinModelDevi* dp,
                                   const int nframes,
                                   const int natoms,
                                   const float* coord,
                                   const float* spin,
                                   const int* atype,
                                   const float* cell,
                                   const float* fparam,
                                   const float* aparam,
                                   const float* charge_spin,
                                   double* energy,
                                   float* force,
                                   float* force_mag,
                                   float* virial,
                                   float* atomic_energy,
                                   float* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model deviation with neighbor list. (double version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
void DP_DeepSpinModelDeviComputeNList3(DP_DeepSpinModelDevi* dp,
                                       const int nframes,
                                       const int natoms,
                                       const double* coord,
                                       const double* spin,
                                       const int* atype,
                                       const double* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       const int ago,
                                       const double* fparam,
                                       const double* aparam,
                                       const double* charge_spin,
                                       double* energy,
                                       double* force,
                                       double* force_mag,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial);

/**
 * @brief Evaluate the energy, force, magnetic force and virial by using a DP
 *spin model deviation with neighbor list. (float version, with charge_spin)
 * @version 3
 * @param[in] dp The DP model deviation to use.
 * @param[in] nframes The number of frames. Only support 1 for now.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] spin The spins of atoms, [0, 0, 0] if no spin. The array should be
 *of size nframes x natoms x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[in] ago Update the internal neighbour list if ago is 0.
 * @param[in] fparam The frame parameters. The array can be of size nframes x
 *dim_fparam.
 * @param[in] aparam The atom parameters. The array can be of size nframes x
 *natoms x dim_aparam.
 * @param[in] charge_spin The per-frame charge/spin input. The array can be of
 *size nframes x dim_chg_spin. Pass NULL to use the model's stored
 *default_chg_spin.
 * @param[out] energy Output energies of all models. The array should be of size
 *nmodels.
 * @param[out] force Output forces of all models. The array should be of size
 *nmodels x natoms x 3.
 * @param[out] force_mag Output magnetic forces of all models. The array should
 *be of size nmodels x natoms x 3.
 * @param[out] virial Output virials of all models. The array should be of size
 *nmodels x 9.
 * @param[out] atomic_energy Output atomic energies of all models. The array
 *should be of size nmodels x natoms.
 * @param[out] atomic_virial Output atomic virials of all models. The array
 *should be of size nmodels x natoms x 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 * @since API version 29
 **/
void DP_DeepSpinModelDeviComputeNListf3(DP_DeepSpinModelDevi* dp,
                                        const int nframes,
                                        const int natoms,
                                        const float* coord,
                                        const float* spin,
                                        const int* atype,
                                        const float* cell,
                                        const int nghost,
                                        const DP_Nlist* nlist,
                                        const int ago,
                                        const float* fparam,
                                        const float* aparam,
                                        const float* charge_spin,
                                        double* energy,
                                        float* force,
                                        float* force_mag,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial);

// Deep Base Model methods
/**
 * @brief Get the cutoff of a DP.
 * @param[in] dpbase The DP to use.
 * @return The cutoff radius.
 * @since API version 24
 */
double DP_DeepBaseModelGetCutoff(DP_DeepBaseModel* dpbase);

/**
 * @brief Get the number of types of a DP.
 * @param[in] dpbase The DP to use.
 * @return The number of types of the DP.
 * @since API version 24
 */
int DP_DeepBaseModelGetNumbTypes(DP_DeepBaseModel* dpbase);

/**
 * @brief Get the number of types with spin of a DP.
 * @param[in] dpbase The DP to use.
 * @return The number of types with spin of the DP.
 * @since API version 24
 */
int DP_DeepBaseModelGetNumbTypesSpin(DP_DeepBaseModel* dpbase);

/**
 * @brief Get the dimension of frame parameters of a DP.
 * @param[in] dpbase The DP to use.
 * @return The dimension of frame parameters of the DP.
 * @since API version 24
 */
int DP_DeepBaseModelGetDimFParam(DP_DeepBaseModel* dpbase);

/**
 * @brief Get the dimension of atomic parameters of a DP.
 * @param[in] dpbase The DP to use.
 * @return The dimension of atomic parameters of the DP.
 * @since API version 24
 */
int DP_DeepBaseModelGetDimAParam(DP_DeepBaseModel* dpbase);

/**
 * @brief Check whether the atomic dimension of atomic parameters is nall
 * instead of nloc.
 *
 * @param[in] dpbase The DP to use.
 * @return true the atomic dimension of atomic parameters is nall
 * @return false the atomic dimension of atomic parameters is nloc
 * @since API version 24
 */
bool DP_DeepBaseModelIsAParamNAll(DP_DeepBaseModel* dpbase);

/**
 * @brief Check if the model has default frame parameters.
 *
 * @param[in] dpbase The DP to use.
 * @return true the model has default frame parameters
 * @return false the model does not have default frame parameters
 * @since API version 26
 */
bool DP_DeepBaseModelHasDefaultFParam(DP_DeepBaseModel* dpbase);

/** Whether the current condition requires a global model-atom count.
 * @since API version 33
 */
bool DP_DeepBaseModelRequiresGlobalNatoms(DP_DeepBaseModel* dpbase);

/** Set the number of model atoms in the global frame, excluding ghosts and
 * virtual types. A nonpositive value restores the per-frame fallback.
 * @since API version 33
 */
void DP_DeepBaseModelSetGlobalNatoms(DP_DeepBaseModel* dpbase, int64_t count);

/**
 * @brief Get the type map of a DP.
 * @param[in] dpbase The DP to use.
 * @return The type map of the DP.
 * @since API version 24
 */
const char* DP_DeepBaseModelGetTypeMap(DP_DeepBaseModel* dpbase);

/**
 * @brief Get one method citation key supplied by the model.
 * @param[in] dpbase The model to query.
 * @param[in] index Zero-based index in archive order.
 * @return A borrowed key valid for the lifetime of the model, or NULL at
 * the end of the list. The caller must not free the key.
 * @since API version 33
 */
const char* DP_DeepBaseModelGetCitationKey(const DP_DeepBaseModel* dpbase,
                                           size_t index);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dpbase The DP to use.
 * @return const char* error message.
 * @since API version 24
 */
const char* DP_DeepBaseModelCheckOK(DP_DeepBaseModel* dpbase);

/**
 * @brief Get the dimension of frame parameters of a DP Model Deviation.
 * @param[in] dpbase The DP Model Deviation to use.
 * @return The dimension of frame parameters of the DP Model Deviation.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetDimFParam(DP_DeepBaseModelDevi* dpbase);
/**
 * @brief Get the dimension of atomic parameters of a DP Model Deviation.
 * @param[in] dpbase The DP Model Deviation to use.
 * @return The dimension of atomic parameters of the DP Model Deviation.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetDimAParam(DP_DeepBaseModelDevi* dpbase);

/**
 * @brief Check whether the atomic dimension of atomic parameters is nall
 * instead of nloc.
 *
 * @param[in] dpbase The DP Model Deviation to use.
 * @return true the atomic dimension of atomic parameters is nall
 * @return false the atomic dimension of atomic parameters is nloc
 * @since API version 24
 */
bool DP_DeepBaseModelDeviIsAParamNAll(DP_DeepBaseModelDevi* dpbase);

/**
 * @brief Check if the model deviation has default frame parameters.
 *
 * @param[in] dpbase The DP Model Deviation to use.
 * @return true the model has default frame parameters
 * @return false the model does not have default frame parameters
 * @since API version 26
 */
bool DP_DeepBaseModelDeviHasDefaultFParam(DP_DeepBaseModelDevi* dpbase);

/**
 * @brief Get the type map of a DP model deviation.
 * @param[in] dpbase The DP model deviation to use.
 * @return The cutoff radius.
 * @since API version 24
 */
double DP_DeepBaseModelDeviGetCutoff(DP_DeepBaseModelDevi* dpbase);

/**
 * @brief Get the number of types of a DP model deviation.
 * @param[in] dpbase The DP model deviation to use.
 * @return The number of types of the DP model deviation.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetNumbTypes(DP_DeepBaseModelDevi* dpbase);

/**
 * @brief Get the number of types with spin of a DP model deviation.
 * @param[in] dpbase The DP model deviation to use.
 * @return The number of types with spin of the DP model deviation.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetNumbTypesSpin(DP_DeepBaseModelDevi* dpbase);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dpbase The DP model deviation to use.
 * @return const char* error message.
 * @since API version 24
 */
const char* DP_DeepBaseModelDeviCheckOK(DP_DeepBaseModelDevi* dpbase);

// DeepPot methods for c_api
/**
 * @brief Get the cutoff of a DP.
 * @param[in] dp The DP to use.
 * @return The cutoff radius.
 */
double DP_DeepPotGetCutoff(DP_DeepPot* dp);

/**
 * @brief Get the number of types of a DP.
 * @param[in] dp The DP to use.
 * @return The number of types of the DP.
 */
int DP_DeepPotGetNumbTypes(DP_DeepPot* dp);

/**
 * @brief Get the number of types with spin of a DP.
 * @param[in] dp The DP to use.
 * @return The number of types with spin of the DP.
 */
int DP_DeepPotGetNumbTypesSpin(DP_DeepPot* dp);

/**
 * @brief Get the dimension of frame parameters of a DP.
 * @param[in] dp The DP to use.
 * @return The dimension of frame parameters of the DP.
 */
int DP_DeepPotGetDimFParam(DP_DeepPot* dp);

/**
 * @brief Get the dimension of atomic parameters of a DP.
 * @param[in] dp The DP to use.
 * @return The dimension of atomic parameters of the DP.
 */
int DP_DeepPotGetDimAParam(DP_DeepPot* dp);

/**
 * @brief Get the dimension of the charge/spin input of a DP.
 * @param[in] dp The DP to use.
 * @return The dimension of the charge/spin input (0 if the model has no
 * charge/spin embedding).
 * @since API version 27
 */
int DP_DeepPotGetDimChgSpin(DP_DeepPot* dp);

/**
 * @brief Fix the charge/spin condition served for the rest of the run.
 * It becomes the condition of every later evaluation that is not given one
 * explicitly. Intended to be called once, before the first evaluation.
 * @param[in] dp The DP to use.
 * @param[in] charge_spin The condition.
 * @param[in] numb_chg_spin The number of values in charge_spin; must equal
 * DP_DeepPotGetDimChgSpin.
 * @since API version 30
 */
extern void DP_DeepPotSetChargeSpin(DP_DeepPot* dp,
                                    const double* charge_spin,
                                    const int numb_chg_spin);

/**
 * @brief Check whether the atomic dimension of atomic parameters is nall
 * instead of nloc.
 *
 * @param[in] dp The DP to use.
 * @return true the atomic dimension of atomic parameters is nall
 * @return false the atomic dimension of atomic parameters is nloc
 */
bool DP_DeepPotIsAParamNAll(DP_DeepPot* dp);

/**
 * @brief Check if the DP has default frame parameters.
 * @param[in] dp The DP to use.
 * @return true the model has default frame parameters
 * @return false the model does not have default frame parameters
 * @since API version 26
 */
bool DP_DeepPotHasDefaultFParam(DP_DeepPot* dp);

/**
 * @brief Get the type map of a DP.
 * @param[in] dp The DP to use.
 * @return The type map of the DP.
 */
const char* DP_DeepPotGetTypeMap(DP_DeepPot* dp);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dp The DP to use.
 * @return const char* error message.
 */
const char* DP_DeepPotCheckOK(DP_DeepPot* dp);

/**
 * @brief Get the dimension of frame parameters of a DP Model Deviation.
 * @param[in] dp The DP Model Deviation to use.
 * @return The dimension of frame parameters of the DP Model Deviation.
 */
int DP_DeepPotModelDeviGetDimFParam(DP_DeepPotModelDevi* dp);
/**
 * @brief Get the dimension of atomic parameters of a DP Model Deviation.
 * @param[in] dp The DP Model Deviation to use.
 * @return The dimension of atomic parameters of the DP Model Deviation.
 */
int DP_DeepPotModelDeviGetDimAParam(DP_DeepPotModelDevi* dp);

/**
 * @brief Get the dimension of the charge/spin input of a DP Model Deviation.
 * @param[in] dp The DP Model Deviation to use.
 * @return The dimension of the charge/spin input (0 if none).
 * @since API version 27
 */
int DP_DeepPotModelDeviGetDimChgSpin(DP_DeepPotModelDevi* dp);

/**
 * @brief Query whether any model of a DP Model Deviation carries a long-range
 * module; see DP_DeepPotHasLongRange.
 * @param[in] dp The DP Model Deviation to use.
 * @since API version 31
 */
extern bool DP_DeepPotModelDeviHasLongRange(DP_DeepPotModelDevi* dp);

/**
 * @brief Fix the charge/spin condition served for the rest of the run.
 * Applied to every model, so that the deviation is taken between models under
 * the same condition.
 * @param[in] dp The DP to use.
 * @param[in] charge_spin The condition.
 * @param[in] numb_chg_spin The number of values in charge_spin; must equal
 * DP_DeepPotModelDeviGetDimChgSpin.
 * @since API version 30
 */
extern void DP_DeepPotModelDeviSetChargeSpin(DP_DeepPotModelDevi* dp,
                                             const double* charge_spin,
                                             const int numb_chg_spin);

/**
 * @brief Check whether the atomic dimension of atomic parameters is nall
 * instead of nloc.
 *
 * @param[in] dp The DP Model Deviation to use.
 * @return true the atomic dimension of atomic parameters is nall
 * @return false the atomic dimension of atomic parameters is nloc
 */
bool DP_DeepPotModelDeviIsAParamNAll(DP_DeepPotModelDevi* dp);

/**
 * @brief Check if the DP model deviation has default frame parameters.
 * @param[in] dp The DP model deviation to use.
 * @return true the model has default frame parameters
 * @return false the model does not have default frame parameters
 * @since API version 26
 */
bool DP_DeepPotModelDeviHasDefaultFParam(DP_DeepPotModelDevi* dp);

/**
 * @brief Get the type map of a DP model deviation.
 * @param[in] dp The DP model deviation to use.
 * @return The cutoff radius.
 */
double DP_DeepPotModelDeviGetCutoff(DP_DeepPotModelDevi* dp);

/**
 * @brief Get the number of types of a DP model deviation.
 * @param[in] dp The DP model deviation to use.
 * @return The number of types of the DP model deviation.
 */
int DP_DeepPotModelDeviGetNumbTypes(DP_DeepPotModelDevi* dp);

/**
 * @brief Get the number of types with spin of a DP model deviation.
 * @param[in] dp The DP model deviation to use.
 * @return The number of types with spin of the DP model deviation.
 */
int DP_DeepPotModelDeviGetNumbTypesSpin(DP_DeepPotModelDevi* dp);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dp The DP model deviation to use.
 * @return const char* error message.
 */
const char* DP_DeepPotModelDeviCheckOK(DP_DeepPotModelDevi* dp);

// DeepSpin methods for c_api
/**
 * @brief Get the cutoff of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The cutoff radius.
 * @since API version 24
 */
double DP_DeepSpinGetCutoff(DP_DeepSpin* dp);

/**
 * @brief Get the number of types of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The number of types of the DP Spin Model.
 * @since API version 24
 */
int DP_DeepSpinGetNumbTypes(DP_DeepSpin* dp);

/**
 * @brief Get the number of types with spin of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The number of types with spin of the DP Spin Model.
 * @since API version 24
 */
int DP_DeepSpinGetNumbTypesSpin(DP_DeepSpin* dp);

/**
 * @brief Copy the magnetic-type flags in model type order.
 * @param[in] dp The spin model.
 * @param[out] flags Array of at least capacity integers. Each flag is 0 or 1.
 * @param[in] capacity Number of elements available in flags.
 * @return Number of flags, zero for absent metadata, or -1 on error.
 * @since API version 33
 */
int DP_DeepSpinGetUseSpin(DP_DeepSpin* dp, int* flags, int capacity);

/**
 * @brief Get the dimension of frame parameters of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The dimension of frame parameters of the DP Spin Model.
 * @since API version 24
 */
int DP_DeepSpinGetDimFParam(DP_DeepSpin* dp);

/**
 * @brief Get the dimension of atomic parameters of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The dimension of atomic parameters of the DP Spin Model.
 * @since API version 24
 */
int DP_DeepSpinGetDimAParam(DP_DeepSpin* dp);

/**
 * @brief Get the dimension of the charge/spin input of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The dimension of the charge/spin input (0 if the model has no
 * charge/spin embedding).
 * @since API version 29
 */
int DP_DeepSpinGetDimChgSpin(DP_DeepSpin* dp);

/**
 * @brief Fix the charge/spin condition served for the rest of the run.
 * It becomes the condition of every later evaluation that is not given one
 * explicitly. Intended to be called once, before the first evaluation.
 * @param[in] dp The DP Spin Model to use.
 * @param[in] charge_spin The condition.
 * @param[in] numb_chg_spin The number of values in charge_spin; must equal
 * DP_DeepSpinGetDimChgSpin.
 * @since API version 30
 */
extern void DP_DeepSpinSetChargeSpin(DP_DeepSpin* dp,
                                     const double* charge_spin,
                                     const int numb_chg_spin);

/**
 * @brief Check whether the atomic dimension of atomic parameters is nall
 * instead of nloc.
 *
 * @param[in] dp The DP Spin Model to use.
 * @return true the atomic dimension of atomic parameters is nall
 * @return false the atomic dimension of atomic parameters is nloc
 * @since API version 24
 */
bool DP_DeepSpinIsAParamNAll(DP_DeepSpin* dp);

/**
 * @brief Check if the DP Spin Model has default frame parameters.
 * @param[in] dp The DP Spin Model to use.
 * @return true the model has default frame parameters
 * @return false the model does not have default frame parameters
 * @since API version 26
 */
bool DP_DeepSpinHasDefaultFParam(DP_DeepSpin* dp);

/**
 * @brief Get the type map of a DP Spin Model.
 * @param[in] dp The DP Spin Model to use.
 * @return The type map of the DP Spin Model.
 * @since API version 24
 */
const char* DP_DeepSpinGetTypeMap(DP_DeepSpin* dp);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dp The DP Spin Model to use.
 * @return const char* error message.
 * @since API version 24
 */
const char* DP_DeepSpinCheckOK(DP_DeepSpin* dp);

/**
 * @brief Get the dimension of frame parameters of a DP Spin Model Deviation.
 * @param[in] dp The DP Spin Model Deviation to use.
 * @return The dimension of frame parameters of the DP Spin Model Deviation.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetDimFParam(DP_DeepSpinModelDevi* dp);
/**
 * @brief Get the dimension of atomic parameters of a DP Spin Model Deviation.
 * @param[in] dp The DP Spin Model Deviation to use.
 * @return The dimension of atomic parameters of the DP Spin Model Deviation.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetDimAParam(DP_DeepSpinModelDevi* dp);

/**
 * @brief Get the dimension of the charge/spin input of a DP Spin Model
 * Deviation.
 * @param[in] dp The DP Spin Model Deviation to use.
 * @return The dimension of the charge/spin input (0 if none).
 * @since API version 29
 */
int DP_DeepSpinModelDeviGetDimChgSpin(DP_DeepSpinModelDevi* dp);

/**
 * @brief Fix the charge/spin condition served for the rest of the run.
 * Applied to every model, so that the deviation is taken between models under
 * the same condition.
 * @param[in] dp The DP Spin Model Deviation to use.
 * @param[in] charge_spin The condition.
 * @param[in] numb_chg_spin The number of values in charge_spin; must equal
 * DP_DeepSpinModelDeviGetDimChgSpin.
 * @since API version 30
 */
extern void DP_DeepSpinModelDeviSetChargeSpin(DP_DeepSpinModelDevi* dp,
                                              const double* charge_spin,
                                              const int numb_chg_spin);

/**
 * @brief Check whether the atomic dimension of atomic parameters is nall
 * instead of nloc.
 *
 * @param[in] dp The DP Spin Model Deviation to use.
 * @return true the atomic dimension of atomic parameters is nall
 * @return false the atomic dimension of atomic parameters is nloc
 * @since API version 24
 */
bool DP_DeepSpinModelDeviIsAParamNAll(DP_DeepSpinModelDevi* dp);

/**
 * @brief Check if the DP Spin Model Deviation has default frame parameters.
 * @param[in] dp The DP Spin Model Deviation to use.
 * @return true the model has default frame parameters
 * @return false the model does not have default frame parameters
 * @since API version 26
 */
bool DP_DeepSpinModelDeviHasDefaultFParam(DP_DeepSpinModelDevi* dp);

/**
 * @brief Get the type map of a DP model deviation.
 * @param[in] dp The DP model deviation to use.
 * @return The cutoff radius.
 * @since API version 24
 */
double DP_DeepSpinModelDeviGetCutoff(DP_DeepSpinModelDevi* dp);

/**
 * @brief Get the number of types of a DP model deviation.
 * @param[in] dp The DP model deviation to use.
 * @return The number of types of the DP model deviation.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetNumbTypes(DP_DeepSpinModelDevi* dp);

/**
 * @brief Get the number of types with spin of a DP model deviation.
 * @param[in] dp The DP model deviation to use.
 * @return The number of types with spin of the DP model deviation.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetNumbTypesSpin(DP_DeepSpinModelDevi* dp);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dp The DP model deviation to use.
 * @return const char* error message.
 * @since API version 24
 */
const char* DP_DeepSpinModelDeviCheckOK(DP_DeepSpinModelDevi* dp);

/**
 * @brief The deep tensor.
 **/
typedef struct DP_DeepTensor DP_DeepTensor;

/**
 * @brief Deep Tensor constructor with initialization.
 * @param[in] c_model The name of the frozen model file.
 * @returns A pointer to the deep tensor.
 **/
extern DP_DeepTensor* DP_NewDeepTensor(const char* c_model);

/**
 * @brief Deep Tensor constructor with initialization.
 *
 * @param c_model The name of the frozen model file.
 * @param gpu_rank The rank of the GPU.
 * @param c_name_scope The name scope.
 * @return DP_DeepTensor* A pointer to the deep tensor.
 */
extern DP_DeepTensor* DP_NewDeepTensorWithParam(const char* c_model,
                                                const int gpu_rank,
                                                const char* c_name_scope);

/**
 * @brief Delete a Deep Tensor.
 *
 * @param dp Deep Tensor to delete.
 */
extern void DP_DeleteDeepTensor(DP_DeepTensor* dt);

/**
 * @brief Evaluate the tensor by using a DP. (double version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] tensor Output tensor.
 **/
extern void DP_DeepTensorComputeTensor(DP_DeepTensor* dt,
                                       const int natom,
                                       const double* coord,
                                       const int* atype,
                                       const double* cell,
                                       double** tensor,
                                       int* size);

/**
 * @brief Evaluate the tensor by using a DP. (float version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] tensor Output tensor.
 * @param[out] size Output size of the tensor.
 **/
extern void DP_DeepTensorComputeTensorf(DP_DeepTensor* dt,
                                        const int natom,
                                        const float* coord,
                                        const int* atype,
                                        const float* cell,
                                        float** tensor,
                                        int* size);

/**
 * @brief Evaluate the tensor by using a DP with the neighbor list. (double
 *version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[out] tensor Output tensor.
 * @param[out] size Output size of the tensor.
 **/
extern void DP_DeepTensorComputeTensorNList(DP_DeepTensor* dt,
                                            const int natom,
                                            const double* coord,
                                            const int* atype,
                                            const double* cell,
                                            const int nghost,
                                            const DP_Nlist* nlist,
                                            double** tensor,
                                            int* size);

/**
 * @brief Evaluate the tensor by using a DP with the neighbor list. (float
 *version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[out] tensor Output tensor.
 * @param[out] size Output size of the tensor.
 **/
extern void DP_DeepTensorComputeTensorNListf(DP_DeepTensor* dt,
                                             const int natom,
                                             const float* coord,
                                             const int* atype,
                                             const float* cell,
                                             const int nghost,
                                             const DP_Nlist* nlist,
                                             float** tensor,
                                             int* size);

/**
 * @brief Evaluate the global tensor, force and virial by using a DP. (double
 *version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] global_tensor Output global tensor.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_tensor Output atomic tensor. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @param[out] size_at Output size of atomic tensor.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepTensorCompute(DP_DeepTensor* dt,
                                 const int natom,
                                 const double* coord,
                                 const int* atype,
                                 const double* cell,
                                 double* global_tensor,
                                 double* force,
                                 double* virial,
                                 double** atomic_tensor,
                                 double* atomic_virial,
                                 int* size_at);

/**
 * @brief Evaluate the global tensor, force and virial by using a DP. (float
 *version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[out] global_tensor Output global tensor.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_tensor Output atomic tensor. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @param[out] size_at Output size of atomic tensor.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepTensorComputef(DP_DeepTensor* dt,
                                  const int natom,
                                  const float* coord,
                                  const int* atype,
                                  const float* cell,
                                  float* global_tensor,
                                  float* force,
                                  float* virial,
                                  float** atomic_tensor,
                                  float* atomic_virial,
                                  int* size_at);

/**
 * @brief Evaluate the global tensor, force and virial by using a DP with the
 *neighbor list. (double version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[out] global_tensor Output global tensor.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_tensor Output atomic tensor. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @param[out] size_at Output size of atomic tensor.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepTensorComputeNList(DP_DeepTensor* dt,
                                      const int natom,
                                      const double* coord,
                                      const int* atype,
                                      const double* cell,
                                      const int nghost,
                                      const DP_Nlist* nlist,
                                      double* global_tensor,
                                      double* force,
                                      double* virial,
                                      double** atomic_tensor,
                                      double* atomic_virial,
                                      int* size_at);

/**
 * @brief Evaluate the global tensor, force and virial by using a DP with the
 *neighbor list. (float version)
 * @param[in] dt The Deep Tensor to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] box The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[out] global_tensor Output global tensor.
 * @param[out] force Output force. The array should be of size natoms x 3.
 * @param[out] virial Output virial. The array should be of size 9.
 * @param[out] atomic_tensor Output atomic tensor. The array should be of size
 *natoms.
 * @param[out] atomic_virial Output atomic virial. The array should be of size
 *natoms x 9.
 * @param[out] size_at Output size of atomic tensor.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DeepTensorComputeNListf(DP_DeepTensor* dt,
                                       const int natom,
                                       const float* coord,
                                       const int* atype,
                                       const float* cell,
                                       const int nghost,
                                       const DP_Nlist* nlist,
                                       float* global_tensor,
                                       float* force,
                                       float* virial,
                                       float** atomic_tensor,
                                       float* atomic_virial,
                                       int* size_at);

/**
 * @brief Get the type map of a Deep Tensor.
 * @param[in] dt The Deep Tensor to use.
 * @return The cutoff radius.
 */
double DP_DeepTensorGetCutoff(DP_DeepTensor* dt);

/**
 * @brief Get the type map of a Deep Tensor.
 * @param[in] dt The Deep Tensor to use.
 * @return The number of types of the Deep Tensor.
 */
int DP_DeepTensorGetNumbTypes(DP_DeepTensor* dt);

/**
 * @brief Get the output dimension of a Deep Tensor.
 * @param[in] dt The Deep Tensor to use.
 * @return The output dimension of the Deep Tensor.
 */
int DP_DeepTensorGetOutputDim(DP_DeepTensor* dt);

/**
 * @brief Get sel types of a Deep Tensor.
 * @param[in] dt The Deep Tensor to use.
 * @return The sel types
 */
int* DP_DeepTensorGetSelTypes(DP_DeepTensor* dt);

/**
 * @brief Get the number of sel types of a Deep Tensor.
 * @param[in] dt The Deep Tensor to use.
 * @return The number of sel types
 */
int DP_DeepTensorGetNumbSelTypes(DP_DeepTensor* dt);

/**
 * @brief Get the type map of a Deep Tensor.
 * @param[in] dt The Deep Tensor to use.
 * @return The type map of the Deep Tensor.
 */
const char* DP_DeepTensorGetTypeMap(DP_DeepTensor* dt);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dt The Deep Tensor to use.
 * @return const char* error message.
 */
const char* DP_DeepTensorCheckOK(DP_DeepTensor* dt);

/**
 * @brief The dipole charge modifier.
 **/
typedef struct DP_DipoleChargeModifier DP_DipoleChargeModifier;

/**
 * @brief Dipole charge modifier constructor with initialization.
 * @param[in] c_model The name of the frozen model file.
 * @returns A pointer to the dipole charge modifier.
 **/
extern DP_DipoleChargeModifier* DP_NewDipoleChargeModifier(const char* c_model);

/**
 * @brief Dipole charge modifier constructor with initialization.
 *
 * @param c_model The name of the frozen model file.
 * @param gpu_rank The rank of the GPU.
 * @param c_name_scope The name scope.
 * @return DP_DipoleChargeModifier* A pointer to the dipole charge modifier.
 */
extern DP_DipoleChargeModifier* DP_NewDipoleChargeModifierWithParam(
    const char* c_model, const int gpu_rank, const char* c_name_scope);

/**
 * @brief Delete a Dipole Charge Modifier.
 *
 * @param dp Dipole Charge Modifier to delete.
 */
extern void DP_DeleteDipoleChargeModifier(DP_DipoleChargeModifier* dcm);

/**
 * @brief Evaluate the force and virial correction by using a dipole charge
 *modifier with the neighbor list. (double version)
 * @param[in] dcm The dipole charge modifier to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size nall
 *x 3.
 * @param[in] atype The atom types. The array should contain nall ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] pairs The pairs of atoms. The list should contain npairs pairs of
 *ints.
 * @param[in] npairs The number of pairs.
 * @param[in] delef_ The electric field on each atom. The array should be of
 *size nframes x nloc x 3.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[out] dfcorr_ Output force correction. The array should be of size
 *nall x 3.
 * @param[out] dvcorr_ Output virial correction. The array should be of size 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DipoleChargeModifierComputeNList(DP_DipoleChargeModifier* dcm,
                                                const int natom,
                                                const double* coord,
                                                const int* atype,
                                                const double* cell,
                                                const int* pairs,
                                                const int npairs,
                                                const double* delef_,
                                                const int nghost,
                                                const DP_Nlist* nlist,
                                                double* dfcorr_,
                                                double* dvcorr_);

/**
 * @brief Evaluate the force and virial correction by using a dipole charge
 *modifier with the neighbor list. (float version)
 * @param[in] dcm The dipole charge modifier to use.
 * @param[in] natoms The number of atoms.
 * @param[in] coord The coordinates of atoms. The array should be of size natoms
 *x 3.
 * @param[in] atype The atom types. The array should contain natoms ints.
 * @param[in] cell The cell of the region. The array should be of size 9. Pass
 *NULL if pbc is not used.
 * @param[in] pairs The pairs of atoms. The list should contain npairs pairs of
 *ints.
 * @param[in] npairs The number of pairs.
 * @param[in] delef_ The electric field on each atom. The array should be of
 *size nframes x natoms x 3.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nlist The neighbor list.
 * @param[out] dfcorr_ Output force correction. The array should be of size
 *natoms x 3.
 * @param[out] dvcorr_ Output virial correction. The array should be of size 9.
 * @warning The output arrays should be allocated before calling this function.
 *Pass NULL if not required.
 **/
extern void DP_DipoleChargeModifierComputeNListf(DP_DipoleChargeModifier* dcm,
                                                 const int natom,
                                                 const float* coord,
                                                 const int* atype,
                                                 const float* cell,
                                                 const int* pairs,
                                                 const int npairs,
                                                 const float* delef_,
                                                 const int nghost,
                                                 const DP_Nlist* nlist,
                                                 float* dfcorr_,
                                                 float* dvcorr_);

/**
 * @brief Get the type map of a DipoleChargeModifier.
 * @param[in] dcm The DipoleChargeModifier to use.
 * @return The cutoff radius.
 */
double DP_DipoleChargeModifierGetCutoff(DP_DipoleChargeModifier* dt);

/**
 * @brief Get the type map of a DipoleChargeModifier.
 * @param[in] dcm The DipoleChargeModifier to use.
 * @return The number of types of the DipoleChargeModifier.
 */
int DP_DipoleChargeModifierGetNumbTypes(DP_DipoleChargeModifier* dt);

/**
 * @brief Get sel types of a DipoleChargeModifier.
 * @param[in] dcm The DipoleChargeModifier to use.
 * @return The sel types
 */
int* DP_DipoleChargeModifierGetSelTypes(DP_DipoleChargeModifier* dt);

/**
 * @brief Get the number of sel types of a DipoleChargeModifier.
 * @param[in] dcm The DipoleChargeModifier to use.
 * @return The number of sel types
 */
int DP_DipoleChargeModifierGetNumbSelTypes(DP_DipoleChargeModifier* dt);

/**
 * @brief Check if there is any exceptions throw.
 *
 * @param dcm The DipoleChargeModifier to use.
 * @return const char* error message.
 */
const char* DP_DipoleChargeModifierCheckOK(DP_DipoleChargeModifier* dcm);

/**
 * @brief Convert PBtxt to PB.
 * @param[in] c_pbtxt The name of the PBtxt file.
 * @param[in] c_pb The name of the PB file.
 **/
extern void DP_ConvertPbtxtToPb(const char* c_pbtxt, const char* c_pb);

/**
 * @brief Print the summary of DeePMD-kit, including the version and the build
 * information.
 * @param[in] c_pre The prefix to each line.
 */
extern void DP_PrintSummary(const char* c_pre);

/**
 * @brief Read a file to a char array.
 * @param[in] c_model The name of the file.
 * @return const char* The char array.
 */
const char* DP_ReadFileToChar(const char* c_model);

/**
 * @brief Read a file to a char array. This version can handle string with '\0'
 * @version 2
 * @param[in] c_model The name of the file.
 * @param[out] size The size of the char array.
 * @return const char* The char array.
 */
const char* DP_ReadFileToChar2(const char* c_model, int* size);

/**
 * @brief Get forward and backward map of selected atoms by
 * atom types.
 * @param[in] natoms The number of atoms.
 * @param[in] atype The atom types of all atoms.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nsel_type The number of selected atom types.
 * @param[in] sel_type The selected atom types.
 * @param[out] fwd_map The forward map with size natoms.
 * @param[out] nreal The number of selected real atoms.
 * @param[out] bkw_map The backward map with size nreal.
 * @param[out] nghost_real The number of selected ghost atoms.
 */
void DP_SelectByType(const int natoms,
                     const int* atype,
                     const int nghost,
                     const int nsel_type,
                     const int* sel_type,
                     int* fwd_map,
                     int* nreal,
                     int* bkw_map,
                     int* nghost_real);

/**
 * @brief Apply the given map to a vector. Assume nframes is 1.
 * @param[in] in The input vector.
 * @param[in] fwd_map The map.
 * @param[in] stride The stride of the input vector.
 * @param[in] nall1 The number of atoms in the input vector.
 * @param[out] nall2 The number of atoms in the output vector.
 * @param[out] out The output vector.
 */
void DP_SelectMapInt(const int* in,
                     const int* fwd_map,
                     const int stride,
                     const int nall1,
                     const int nall2,
                     int* out);

/**
 * @brief Destroy a char array.
 *
 * @param c_str The char array.
 */
void DP_DeleteChar(const char* c_str);

#ifdef __cplusplus
} /* end extern "C" */
#endif
