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

/**
 * @file
 * @brief Model inference with the C API.
 *
 * @par Status and ownership
 * Call the matching CheckOK function after construction, configuration
 * and evaluation. Check errors before relying on a false capability query.
 * An empty string means success. Passing NULL to a CheckOK function
 * returns a non-empty diagnostic. Treat a NULL status string as a failure.
 * Free every status string with DP_DeleteChar, including empty ones.
 * If construction fails, read the message and release the handle with
 * its matching DP_Delete function.
 * On an initialized handle, each subsequent successful call clears any
 * prior recoverable error, including retries with valid inputs or
 * supported outputs. The GetBase functions borrow a view of a concrete
 * handle and share its status. Delete only the original handle.
 * Serialize each call and its status check across all views of a handle.
 * Use separate handles for concurrent host calls.
 *
 * @par Loading models
 * Pass paths to .pt2 files. Models run on the target they were compiled for.
 * For CUDA, pass a nonnegative gpu_rank. The device index is gpu_rank modulo
 * the visible device count. The default is zero. CPU models ignore gpu_rank.
 *
 * @par Units and layout
 * Use angstroms for coordinates and cell lengths. Energies and virials use
 * eV and Cartesian forces use eV per angstrom. Spin models take atomic
 * moments in Bohr magnetons and return magnetic forces in eV per Bohr
 * magneton. Give nonmagnetic sites zero moments. A two-value charge_spin
 * row contains total charge in elementary charge units, then spin
 * multiplicity. Arrays are row-major. Type indices start at zero in model
 * order. For periodic frames supply cells with lattice vectors as rows.
 * For nonperiodic frames pass NULL.
 *
 * @par Host evaluation of energy models
 * Allocate each requested output and pass NULL for the others. System
 * energies always use double precision. Request atomic energies and
 * virials independently. Atomic virials require a model exported with
 * this output. Pass NULL for absent parameters. Supply fparam when its
 * width is positive and the model has no default. Supply aparam when its
 * width is positive.
 *
 * Omitting charge_spin selects the current condition, initially the archive
 * default if present. Without a default, supply the condition or use
 * SetChargeSpin. For a model restricted to one condition per call, each
 * explicit row must match the current condition. Omit charge_spin when
 * its width is zero.
 *
 * @par GPU API migration
 * Replace DP_DeepPotComputeCanonicalGraphGPU (versions 28 through 30)
 * with DP_DPA4ComputeCanonicalGraphGPU2, and
 * DP_DeepSpinComputeCanonicalGraphGPU (version 30) with
 * DP_DPA4SpinComputeCanonicalGraphGPU2. Recompile callers with the
 * corresponding argument list.
 */

/** C API version.
 *
 * A pull request may increment the target branch's C API version at most
 * once. All C API changes in the pull request share that version.
 *
 * @since API version 22
 */
#define DP_C_API_VERSION 34

/**
 * @brief Borrowed neighbor list and optional communication plan.
 * Keep the index arrays, neighbor rows, owner map and communication
 * buffers valid at stable addresses while using the list. Rebuild the
 * handle to change the row count or the addresses passed at construction.
 */
typedef struct DP_Nlist DP_Nlist;

/**
 * @brief Describe inum_ central atoms in row order.
 * For row r, ilist_[r] is the center. Its numneigh_[r] neighbor indices
 * are in firstneigh_[r]. See DP_Nlist for the lifetime of these arrays.
 */
extern DP_Nlist* DP_NewNlist(int inum_,
                             int* ilist_,
                             int* numneigh_,
                             int** firstneigh_);

/**
 * @brief Extend DP_NewNlist with a plan of nswap exchanges.
 * The first four arguments and array lifetimes follow DP_NewNlist.
 * Swap s sends sendnum[s] atoms from sendlist[s] to rank sendproc[s]
 * and receives recvnum[s] atoms from rank recvproc[s]. firstrecv[s]
 * is the first ghost atom index written by swap s. Pass the address
 * of the partition's MPI_Comm in world and its size in nprocs. One
 * rank selects the single-rank program. Distributed execution may
 * require a communication-capable model.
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
 * An entry of -1 denotes padding. Decode other entries as firstneigh[r][k] &
 * mask.
 * @since API version 23
 */
extern void DP_NlistSetMask(DP_Nlist* nl, int mask);

/**
 * Supply an owner index per input atom, ghosts included, when folding
 * periodic images or reading local owner features. For every retained
 * atom i, mapping[i] is the original index of its retained local owner.
 * The map is optional without ghosts. Reading owner features alone
 * does not fold ghost forces.
 * @since API version 25
 */
extern void DP_NlistSetMapping(DP_Nlist* nl, int* mapping);

/// Release the list handle. The caller owns the arrays.
extern void DP_DeleteNlist(DP_Nlist* nl);

/// Return a copy of the status. Release it with DP_DeleteChar.
const char* DP_NlistCheckOK(DP_Nlist* dp);

/** Base view of a potential or spin model.
 * @since API version 24
 */
typedef struct DP_DeepBaseModel DP_DeepBaseModel;

/**
 * Release an owned base handle. Never delete a borrowed GetBase view.
 * @since API version 24
 */
extern void DP_DeleteDeepBaseModel(DP_DeepBaseModel* dp);

/** Base view of an ensemble.
 * @since API version 24
 */
typedef struct DP_DeepBaseModelDevi DP_DeepBaseModelDevi;

/**
 * Release an owned base handle. Never delete a borrowed GetBase view.
 * @since API version 24
 */
extern void DP_DeleteDeepBaseModelDevi(DP_DeepBaseModelDevi* dp);

/** Potential model. */
typedef struct DP_DeepPot DP_DeepPot;

/// Load the .pt2 model by path.
extern DP_DeepPot* DP_NewDeepPot(const char* c_model);

/// Load the model by path. Pass NULL or an empty string as file content.
extern DP_DeepPot* DP_NewDeepPotWithParam(const char* c_model,
                                          const int gpu_rank,
                                          const char* c_file_content);

/// Load the .pt2 model by path. Pass NULL and zero for file content and size.
extern DP_DeepPot* DP_NewDeepPotWithParam2(const char* c_model,
                                           const int gpu_rank,
                                           const char* c_file_content,
                                           const int size_file_content);

/**
 * Borrow a base view until the concrete handle is deleted.
 * @since API version 34
 */
DP_DeepBaseModel* DP_DeepPotGetBase(DP_DeepPot* dp);

/// Release the handle and invalidate any borrowed views.
extern void DP_DeleteDeepPot(DP_DeepPot* dp);

/** Spin model.
 * @since API version 24
 */
typedef struct DP_DeepSpin DP_DeepSpin;

/**
 * Load the .pt2 model by path.
 * @since API version 24
 */
extern DP_DeepSpin* DP_NewDeepSpin(const char* c_model);

/**
 * Load the .pt2 model by path. Pass NULL and zero for file content and size.
 * @since API version 24
 */
extern DP_DeepSpin* DP_NewDeepSpinWithParam2(const char* c_model,
                                             const int gpu_rank,
                                             const char* c_file_content,
                                             const int size_file_content);

/**
 * Borrow a base view until the concrete handle is deleted.
 * @since API version 34
 */
DP_DeepBaseModel* DP_DeepSpinGetBase(DP_DeepSpin* dp);

/**
 * Release the handle and invalidate any borrowed views.
 * @since API version 24
 */
extern void DP_DeleteDeepSpin(DP_DeepSpin* dp);

/** Ensemble of potentials. */
typedef struct DP_DeepPotModelDevi DP_DeepPotModelDevi;

/// Load the .pt2 files in model order.
extern DP_DeepPotModelDevi* DP_NewDeepPotModelDevi(const char** c_models,
                                                   int n_models);

/**
 * Load n_models paths. Pass NULL for c_file_contents and size_file_contents
 * and zero for n_file_contents.
 */
extern DP_DeepPotModelDevi* DP_NewDeepPotModelDeviWithParam(
    const char** c_model,
    const int n_models,
    const int gpu_rank,
    const char** c_file_contents,
    const int n_file_contents,
    const int* size_file_contents);

/**
 * Borrow a base view until the concrete handle is deleted.
 * @since API version 34
 */
DP_DeepBaseModelDevi* DP_DeepPotModelDeviGetBase(DP_DeepPotModelDevi* dp);

/// Release the handle and invalidate any borrowed views.
extern void DP_DeleteDeepPotModelDevi(DP_DeepPotModelDevi* dp);

/** Ensemble of spin models.
 * @since API version 24
 */
typedef struct DP_DeepSpinModelDevi DP_DeepSpinModelDevi;

/**
 * Load the .pt2 files in model order.
 * @since API version 24
 */
extern DP_DeepSpinModelDevi* DP_NewDeepSpinModelDevi(const char** c_models,
                                                     int n_models);

/**
 * Load n_models paths. Pass NULL for c_file_contents and size_file_contents
 * and zero for n_file_contents.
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
 * Borrow a base view until the concrete handle is deleted.
 * @since API version 34
 */
DP_DeepBaseModelDevi* DP_DeepSpinModelDeviGetBase(DP_DeepSpinModelDevi* dp);

/**
 * Release the handle and invalidate any borrowed views.
 * @since API version 24
 */
extern void DP_DeleteDeepSpinModelDevi(DP_DeepSpinModelDevi* dp);

/**
 * @name Frames with shared atom types
 *
 * For F = nframes and N = natoms, both positive, supply coord (F, N, 3),
 * atype (N) and, for periodic frames, cell (F, 9). Spin models also take
 * spin (F, N, 3). Parameters have shapes (F, dim_fparam) and
 * (F, N, dim_aparam). The Compute3 variants also accept charge_spin
 * (F, dim_chg_spin) in the precision of coord. Pass a complete batch for
 * each supplied array. The Compute2 variants use the current condition.
 *
 * Outputs are energy (F), force (F, N, 3), virial (F, 9), atomic_energy
 * (F, N) and atomic_virial (F, N, 9). For spin models, force_mag has
 * the shape of force.
 * @{
 */

/// @since API version 27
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

/// @since API version 27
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

/// @since API version 29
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

/// @since API version 29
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

/// @since API version 24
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

/// @since API version 24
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

/** @} */

/**
 * @name Frames with separate atom types
 *
 * Supply a separate type array for each frame, with the same number
 * of atoms in every frame. The type array has shape (nframes, natoms).
 * Other shapes follow DP_DeepPotCompute2. This call uses the current
 * condition for every frame. For distinct conditions, group the frames
 * and call DP_DeepPotSetChargeSpin before each group.
 * @{
 */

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

/** @} */

/**
 * @name Single frame with an external neighbor list
 *
 * Use the shared-type layout with nframes = 1, including for an empty
 * partition. The final nghost of natoms input rows are ghosts. Supply
 * nsites * dim_aparam values, where nsites equals natoms if the model's
 * IsAParamNAll query returns true and natoms - nghost otherwise.
 *
 * Set ago to zero when rebuilding the list or changing atom order.
 * The runtime checks the mask, retained rows and required owner map
 * on each call. Outputs retain input order. Only owners contribute
 * energy. Complete single-domain graphs fold periodic images onto owners.
 * Bounded or distributed graphs may retain image rows. Return their force,
 * magnetic force and atomic virial contributions to the owners.
 *
 * For a distributed frame, install the condition with SetChargeSpin before
 * querying DP_DeepBaseModelRequiresGlobalNatoms on the GetBase view.
 * A per-call condition does not change the query. If required, pass the
 * total number of mapped physical atoms to DP_DeepBaseModelSetGlobalNatoms
 * on every rank. Pass zero to restore per-frame counting for complete frames.
 *
 * @see DP_DeepPotIsAParamNAll
 * @see DP_DeepSpinIsAParamNAll
 * @{
 */

/// @since API version 27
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

/// @since API version 27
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

/// @since API version 29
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

/// @since API version 29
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

/// @since API version 24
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

/// @since API version 24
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

/** @} */

/**
 * @name Ensemble predictions for one frame
 *
 * Set nframes = 1. Each member evaluates the same frame. For N atoms,
 * supply 3N coordinates and a cell of nine values or NULL. Provide
 * 3N moments for spin models. Type indices must have the same meaning
 * for every member. The first member supplies type and parameter metadata.
 * The cutoff is the maximum. A potential ensemble reports long range if
 * any member uses it. Explicit parameters must match every member's widths
 * and ghost layout. Omit charge_spin if any member is unconditioned.
 * Omit a frame parameter only when each member that needs it provides
 * its own default.
 *
 * Outputs are in model order, with one contiguous block per member.
 * Each block has one energy, 3N forces and nine virial components,
 * plus 3N magnetic force components for spin models. Optional atomic
 * fields have N energy and 9N virial values per member.
 * @{
 */

/// @since API version 27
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

/// @since API version 27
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

/// @since API version 29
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

/// @since API version 29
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

/// @since API version 24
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

/// @since API version 24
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

/** @} */

/**
 * @name Ensembles with an external neighbor list
 *
 * The single-frame external layout, ago, ghost rows and per-model output
 * blocks apply. For each model supply the same nsites * dim_aparam values.
 * With an empty cell, use long-range interactions in every potential or
 * in none. In a domain decomposition requiring global normalization,
 * evaluate each member individually and set the total number of mapped
 * physical atoms on each model before evaluation.
 *
 * @see DP_DeepPotModelDeviIsAParamNAll
 * @see DP_DeepSpinModelDeviIsAParamNAll
 * @see DP_DeepBaseModelSetGlobalNatoms
 * @{
 */

/// @since API version 27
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

/// @since API version 27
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

/// @since API version 29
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

/// @since API version 29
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

/// @since API version 24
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

/// @since API version 24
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

/** @} */

/**
 * @name Single-frame calls without parameter arrays
 *
 * Use the corresponding parameterized operation for explicit frame counts.
 * @{
 */

/**
 * @deprecated Use DP_DeepPotCompute2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotCompute(DP_DeepPot* dp,
                              const int natoms,
                              const double* coord,
                              const int* atype,
                              const double* cell,
                              double* energy,
                              double* force,
                              double* virial,
                              double* atomic_energy,
                              double* atomic_virial);

/**
 * @deprecated Use DP_DeepPotComputef2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotComputef(DP_DeepPot* dp,
                               const int natoms,
                               const float* coord,
                               const int* atype,
                               const float* cell,
                               double* energy,
                               float* force,
                               float* virial,
                               float* atomic_energy,
                               float* atomic_virial);

/**
 * @deprecated Use DP_DeepPotComputeNList2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotComputeNList(DP_DeepPot* dp,
                                   const int natoms,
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
 * @deprecated Use DP_DeepPotComputeNListf2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotComputeNListf(DP_DeepPot* dp,
                                    const int natoms,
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
 * @deprecated Use DP_DeepPotModelDeviCompute2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotModelDeviCompute(DP_DeepPotModelDevi* dp,
                                       const int natoms,
                                       const double* coord,
                                       const int* atype,
                                       const double* cell,
                                       double* energy,
                                       double* force,
                                       double* virial,
                                       double* atomic_energy,
                                       double* atomic_virial);

/**
 * @deprecated Use DP_DeepPotModelDeviComputef2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotModelDeviComputef(DP_DeepPotModelDevi* dp,
                                        const int natoms,
                                        const float* coord,
                                        const int* atype,
                                        const float* cell,
                                        double* energy,
                                        float* force,
                                        float* virial,
                                        float* atomic_energy,
                                        float* atomic_virial);

/**
 * @deprecated Use DP_DeepPotModelDeviComputeNList2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotModelDeviComputeNList(DP_DeepPotModelDevi* dp,
                                            const int natoms,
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
 * @deprecated Use DP_DeepPotModelDeviComputeNListf2 with nframes = 1 and
 * NULL for unused parameters.
 */
extern void DP_DeepPotModelDeviComputeNListf(DP_DeepPotModelDevi* dp,
                                             const int natoms,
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

/** @} */

/**
 * Use host evaluation if false. Otherwise, check
 * DP_DeepPotUsesCanonicalGraphInference for the compact graph layout.
 * For other graphs use DP_DeepPotUsesFP32EdgeVectors to select
 * DP_DeepPotComputeEdgesGPUFloat32 or DP_DeepPotComputeEdgesGPU.
 * @since API version 28
 */
extern bool DP_DeepPotSupportsDeviceEdgeInference(DP_DeepPot* dp);

/**
 * Return true if ordinary GPU edge vectors must be FP32.
 * @since API version 28
 */
extern bool DP_DeepPotUsesFP32EdgeVectors(DP_DeepPot* dp);

/**
 * @brief Evaluate a complete graph with FP64 edge vectors.
 * Device arrays use the model device. Supply edges in nondecreasing order
 * of destination index. Keep the displacement vectors in the same order.
 * d_edge_index (2, nedge) stores sources then destinations. Each vector in
 * d_edge_vec (nedge, 3) points from the destination to the chosen source
 * image in angstroms. Supply one d_atype per node.
 *
 * Use nall_nodes = 0 or nloc for a folded graph. For an extended
 * graph include ghost nodes in nall_nodes. Allocate d_atom_energy
 * for nloc owners and d_force for three values per node. Optional
 * d_atom_virial holds nine values per node. Return ghost contributions
 * to their owners. Distributed message passing requires a model with
 * communication support and comm_nlist on every rank, including those
 * without ghosts. A long-range model requires a complete nonperiodic
 * frame on one rank with d_coord (nloc, 3) and no comm_nlist.
 *
 * On the host supply dim_fparam values unless the model provides a
 * default, and nloc * dim_aparam values for owned atoms. Specify
 * sizes in elements. Pass NULL and zero for an absent field.
 * @see DP_DeepPotHasDefaultFParam
 * @see DP_DeepPotGetDimFParam
 * @see DP_DeepPotGetDimAParam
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
 * Use FP32 d_edge_vec with the layout of DP_DeepPotComputeEdgesGPU.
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
 * Return true if the model includes a long-range module. Such models
 * require a complete system.
 * @see DP_DeepPotComputeEdgesGPU
 * @see DP_DPA4ComputeCanonicalGraphGPU2
 * @since API version 31
 */
extern bool DP_DeepPotHasLongRange(DP_DeepPot* dp);

/**
 * Return the subdivision plan, with zero hops when unavailable.
 * @since API version 34
 */
extern DP_CanonicalSlab DP_DeepPotGetCanonicalSlab(const DP_DeepPot* dp);

/**
 * Return true if the model requires compact canonical graphs on the GPU.
 * @since API version 28
 */
extern bool DP_DeepPotUsesCanonicalGraphInference(DP_DeepPot* dp);

/**
 * Return true if calls without atomic virials still require the source CSR.
 * @since API version 31
 */
extern bool DP_DeepPotCanonicalGraphRequiresSourceCSR(DP_DeepPot* dp);

/**
 * Return true if halo nodes require a feature exchange with their owners.
 * @since API version 31
 */
extern bool DP_DeepPotCanonicalGraphRequiresHalo(DP_DeepPot* dp);

/**
 * @brief Evaluate a compact canonical graph on the GPU.
 * Long-range models require d_coord with one position per node and
 * a host cell for periodic systems. Other models ignore both arrays.
 * See canonical_graph.h for array layouts, stream lifetime, collective
 * participation and ghost contributions. This function reads only the
 * seven exchange fields through d_sendlist. Pass NULL for an unused halo.
 * @see DP_DeepPotCanonicalGraphRequiresSourceCSR
 * @see DP_DeepPotCanonicalGraphRequiresHalo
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
 * Evaluate with an optional engine step and a fully initialized halo
 * plan. See DP_CanonicalStep for callback outputs and force ownership.
 * A partition communicator with collective set and a nonzero
 * plan_generation on every rank permits coordinated replay.
 * @see DP_DPA4ComputeCanonicalGraphGPU2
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
 * Evaluate without a halo exchange plan. If the model requires one,
 * use DP_DPA4ComputeCanonicalGraphGPU2.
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
 * Return true if the model requires compact canonical graphs on the GPU.
 * @since API version 30
 */
extern bool DP_DeepSpinUsesCanonicalGraphInference(DP_DeepSpin* dp);

/**
 * Return true if calls without atomic virials still require the source CSR.
 * @since API version 32
 */
extern bool DP_DeepSpinCanonicalGraphRequiresSourceCSR(DP_DeepSpin* dp);

/**
 * Return true if halo nodes require a feature exchange with their owners.
 * @since API version 31
 */
extern bool DP_DeepSpinCanonicalGraphRequiresHalo(DP_DeepSpin* dp);

/**
 * @brief Evaluate a native-spin DPA4 model with a compact graph on the GPU.
 * Supply FP32 d_spin (nall_nodes, 3) in Bohr magnetons, including each
 * owner's moment on halo nodes. d_force_mag has the same shape.
 * See canonical_graph.h for array layouts, stream lifetime, collective
 * participation and ghost contributions. This function reads only the
 * seven exchange fields through d_sendlist. Pass NULL for an unused halo.
 * @see DP_DeepSpinCanonicalGraphRequiresSourceCSR
 * @see DP_DeepSpinCanonicalGraphRequiresHalo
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
 * Evaluate with an optional engine step and a fully initialized halo
 * plan. See DP_CanonicalStep for callback outputs and force ownership.
 * A partition communicator with collective set and a nonzero
 * plan_generation on every rank permits coordinated replay.
 * @see DP_DPA4SpinComputeCanonicalGraphGPU2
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
 * Evaluate without a halo exchange plan. If the model requires one,
 * use DP_DPA4SpinComputeCanonicalGraphGPU2.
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
 * Return true if the model uses native spin.
 * @since API version 30
 */
extern bool DP_DeepSpinUsesNativeSpinScheme(DP_DeepSpin* dp);

/**
 * Return a borrowed displacement multiplier per model type or NULL
 * for native spin. Do not modify or free the array. It remains valid
 * until the model is deleted.
 * @since API version 34
 */
extern const double* DP_DeepSpinGetVirtualScale(const DP_DeepSpin* dp);

/**
 * @name DeepBaseModel queries and status
 *
 * Check the handle after changing model settings.
 * @{
 */

/**
 * Number of parameter values per frame.
 * @since API version 24
 */
int DP_DeepBaseModelGetDimFParam(DP_DeepBaseModel* dpbase);

/**
 * Number of parameter values per atom.
 * @since API version 24
 */
int DP_DeepBaseModelGetDimAParam(DP_DeepBaseModel* dpbase);

/**
 * Cutoff radius in angstroms.
 * @since API version 24
 */
double DP_DeepBaseModelGetCutoff(DP_DeepBaseModel* dpbase);

/**
 * Number of atom types.
 * @since API version 24
 */
int DP_DeepBaseModelGetNumbTypes(DP_DeepBaseModel* dpbase);

/**
 * Number of magnetic atom types.
 * @since API version 24
 */
int DP_DeepBaseModelGetNumbTypesSpin(DP_DeepBaseModel* dpbase);

/**
 * Return true if aparam includes ghost atoms.
 * @since API version 24
 */
bool DP_DeepBaseModelIsAParamNAll(DP_DeepBaseModel* dpbase);

/**
 * Return true if the model supplies default frame parameters.
 * @since API version 26
 */
bool DP_DeepBaseModelHasDefaultFParam(DP_DeepBaseModel* dpbase);

/**
 * Return a space-separated copy of the type names in model order.
 * Free it with DP_DeleteChar.
 * @since API version 24
 */
const char* DP_DeepBaseModelGetTypeMap(DP_DeepBaseModel* dpbase);

/**
 * Return a copy of the status. Release it with DP_DeleteChar.
 * @since API version 24
 */
const char* DP_DeepBaseModelCheckOK(DP_DeepBaseModel* dpbase);

/**
 * Return true if the current condition requires a global atom count.
 * @since API version 33
 */
bool DP_DeepBaseModelRequiresGlobalNatoms(DP_DeepBaseModel* dpbase);

/**
 * Set the number of physical model atoms across all domains, excluding
 * ghosts and virtual types. A nonpositive count restores per-frame
 * normalization.
 * @since API version 33
 */
void DP_DeepBaseModelSetGlobalNatoms(DP_DeepBaseModel* dpbase, int64_t count);

/**
 * Return the key at a zero-based archive index or NULL past the end.
 * The key belongs to the model and stays valid until model deletion.
 * Do not free it.
 * @since API version 33
 */
const char* DP_DeepBaseModelGetCitationKey(const DP_DeepBaseModel* dpbase,
                                           size_t index);

/** @} */

/**
 * @name DeepBaseModelDevi queries and status
 *
 * Queries describe the first member unless otherwise specified.
 * @{
 */

/**
 * Number of parameter values per frame.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetDimFParam(DP_DeepBaseModelDevi* dpbase);

/**
 * Number of parameter values per atom.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetDimAParam(DP_DeepBaseModelDevi* dpbase);

/**
 * Largest member cutoff in angstroms.
 * @since API version 24
 */
double DP_DeepBaseModelDeviGetCutoff(DP_DeepBaseModelDevi* dpbase);

/**
 * Number of atom types.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetNumbTypes(DP_DeepBaseModelDevi* dpbase);

/**
 * Number of magnetic atom types.
 * @since API version 24
 */
int DP_DeepBaseModelDeviGetNumbTypesSpin(DP_DeepBaseModelDevi* dpbase);

/**
 * Return true if aparam includes ghost atoms.
 * @since API version 24
 */
bool DP_DeepBaseModelDeviIsAParamNAll(DP_DeepBaseModelDevi* dpbase);

/**
 * Return true if the model supplies default frame parameters.
 * @since API version 26
 */
bool DP_DeepBaseModelDeviHasDefaultFParam(DP_DeepBaseModelDevi* dpbase);

/**
 * Return a copy of the status. Release it with DP_DeleteChar.
 * @since API version 24
 */
const char* DP_DeepBaseModelDeviCheckOK(DP_DeepBaseModelDevi* dpbase);

/** @} */

/**
 * @name DeepPot queries and status
 *
 * Check the handle after changing model settings.
 * @{
 */

/// Number of parameter values per frame.
int DP_DeepPotGetDimFParam(DP_DeepPot* dp);

/**
 * Return true if the compiled model receives frame parameters in FP32.
 * Models without frame parameters return false.
 * @since API version 34
 */
bool DP_DeepPotUsesFP32FParam(DP_DeepPot* dp);

/// Number of parameter values per atom.
int DP_DeepPotGetDimAParam(DP_DeepPot* dp);

/**
 * Number of charge and spin values per frame, or zero if unconditioned.
 * @since API version 27
 */
int DP_DeepPotGetDimChgSpin(DP_DeepPot* dp);

/**
 * Set the current condition. The width returned by
 * DP_DeepPotGetDimChgSpin(dp) must be positive. Pass that width
 * as numb_chg_spin and supply a complete row.
 * @since API version 30
 */
extern void DP_DeepPotSetChargeSpin(DP_DeepPot* dp,
                                    const double* charge_spin,
                                    const int numb_chg_spin);

/// Cutoff radius in angstroms.
double DP_DeepPotGetCutoff(DP_DeepPot* dp);

/// Number of atom types.
int DP_DeepPotGetNumbTypes(DP_DeepPot* dp);

/// Number of magnetic atom types.
int DP_DeepPotGetNumbTypesSpin(DP_DeepPot* dp);

/// Return true if aparam includes ghost atoms.
bool DP_DeepPotIsAParamNAll(DP_DeepPot* dp);

/**
 * Return true if the model supplies default frame parameters.
 * @since API version 26
 */
bool DP_DeepPotHasDefaultFParam(DP_DeepPot* dp);

/**
 * Return a space-separated copy of the type names in model order.
 * Free it with DP_DeleteChar.
 */
const char* DP_DeepPotGetTypeMap(DP_DeepPot* dp);

/// Return a copy of the status. Release it with DP_DeleteChar.
const char* DP_DeepPotCheckOK(DP_DeepPot* dp);

/** @} */

/**
 * @name DeepPotModelDevi queries and status
 *
 * Queries describe the first member unless otherwise specified.
 * @{
 */

/// Number of parameter values per frame.
int DP_DeepPotModelDeviGetDimFParam(DP_DeepPotModelDevi* dp);

/// Number of parameter values per atom.
int DP_DeepPotModelDeviGetDimAParam(DP_DeepPotModelDevi* dp);

/**
 * Number of charge and spin values per frame, or zero if unconditioned.
 * @since API version 27
 */
int DP_DeepPotModelDeviGetDimChgSpin(DP_DeepPotModelDevi* dp);

/**
 * Set the current condition on every member. The width returned by
 * DP_DeepPotModelDeviGetDimChgSpin(dp) must be positive. Pass that width
 * as numb_chg_spin and supply a complete row. Every member must
 * support the supplied condition.
 * @since API version 30
 */
extern void DP_DeepPotModelDeviSetChargeSpin(DP_DeepPotModelDevi* dp,
                                             const double* charge_spin,
                                             const int numb_chg_spin);

/// Largest member cutoff in angstroms.
double DP_DeepPotModelDeviGetCutoff(DP_DeepPotModelDevi* dp);

/// Number of atom types.
int DP_DeepPotModelDeviGetNumbTypes(DP_DeepPotModelDevi* dp);

/// Number of magnetic atom types.
int DP_DeepPotModelDeviGetNumbTypesSpin(DP_DeepPotModelDevi* dp);

/// Return true if aparam includes ghost atoms.
bool DP_DeepPotModelDeviIsAParamNAll(DP_DeepPotModelDevi* dp);

/**
 * Return true if the model supplies default frame parameters.
 * @since API version 26
 */
bool DP_DeepPotModelDeviHasDefaultFParam(DP_DeepPotModelDevi* dp);

/// Return a copy of the status. Release it with DP_DeleteChar.
const char* DP_DeepPotModelDeviCheckOK(DP_DeepPotModelDevi* dp);

/**
 * Return true if any member includes a long-range module.
 * @since API version 31
 */
extern bool DP_DeepPotModelDeviHasLongRange(DP_DeepPotModelDevi* dp);

/** @} */

/**
 * @name DeepSpin queries and status
 *
 * Check the handle after changing model settings.
 * @{
 */

/**
 * Number of parameter values per frame.
 * @since API version 24
 */
int DP_DeepSpinGetDimFParam(DP_DeepSpin* dp);

/**
 * Number of parameter values per atom.
 * @since API version 24
 */
int DP_DeepSpinGetDimAParam(DP_DeepSpin* dp);

/**
 * Number of charge and spin values per frame, or zero if unconditioned.
 * @since API version 29
 */
int DP_DeepSpinGetDimChgSpin(DP_DeepSpin* dp);

/**
 * Set the current condition. The width returned by
 * DP_DeepSpinGetDimChgSpin(dp) must be positive. Pass that width
 * as numb_chg_spin and supply a complete row.
 * @since API version 30
 */
extern void DP_DeepSpinSetChargeSpin(DP_DeepSpin* dp,
                                     const double* charge_spin,
                                     const int numb_chg_spin);

/**
 * Cutoff radius in angstroms.
 * @since API version 24
 */
double DP_DeepSpinGetCutoff(DP_DeepSpin* dp);

/**
 * Number of atom types.
 * @since API version 24
 */
int DP_DeepSpinGetNumbTypes(DP_DeepSpin* dp);

/**
 * Number of magnetic atom types.
 * @since API version 24
 */
int DP_DeepSpinGetNumbTypesSpin(DP_DeepSpin* dp);

/**
 * Return true if aparam includes ghost atoms.
 * @since API version 24
 */
bool DP_DeepSpinIsAParamNAll(DP_DeepSpin* dp);

/**
 * Return true if the model supplies default frame parameters.
 * @since API version 26
 */
bool DP_DeepSpinHasDefaultFParam(DP_DeepSpin* dp);

/**
 * Return a space-separated copy of the type names in model order.
 * Free it with DP_DeleteChar.
 * @since API version 24
 */
const char* DP_DeepSpinGetTypeMap(DP_DeepSpin* dp);

/**
 * Return a copy of the status. Release it with DP_DeleteChar.
 * @since API version 24
 */
const char* DP_DeepSpinCheckOK(DP_DeepSpin* dp);

/**
 * Allocate DP_DeepSpinGetNumbTypes(dp) integers and pass that count as
 * capacity. A value of 1 marks a magnetic type. Return the number of
 * flags written, zero for absent metadata or -1 on error.
 * @since API version 33
 */
int DP_DeepSpinGetUseSpin(DP_DeepSpin* dp, int* flags, int capacity);

/** @} */

/**
 * @name DeepSpinModelDevi queries and status
 *
 * Queries describe the first member unless otherwise specified.
 * @{
 */

/**
 * Number of parameter values per frame.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetDimFParam(DP_DeepSpinModelDevi* dp);

/**
 * Number of parameter values per atom.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetDimAParam(DP_DeepSpinModelDevi* dp);

/**
 * Number of charge and spin values per frame, or zero if unconditioned.
 * @since API version 29
 */
int DP_DeepSpinModelDeviGetDimChgSpin(DP_DeepSpinModelDevi* dp);

/**
 * Set the current condition on every member. The width returned by
 * DP_DeepSpinModelDeviGetDimChgSpin(dp) must be positive. Pass that width
 * as numb_chg_spin and supply a complete row. Every member must
 * support the supplied condition.
 * @since API version 30
 */
extern void DP_DeepSpinModelDeviSetChargeSpin(DP_DeepSpinModelDevi* dp,
                                              const double* charge_spin,
                                              const int numb_chg_spin);

/**
 * Largest member cutoff in angstroms.
 * @since API version 24
 */
double DP_DeepSpinModelDeviGetCutoff(DP_DeepSpinModelDevi* dp);

/**
 * Number of atom types.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetNumbTypes(DP_DeepSpinModelDevi* dp);

/**
 * Number of magnetic atom types.
 * @since API version 24
 */
int DP_DeepSpinModelDeviGetNumbTypesSpin(DP_DeepSpinModelDevi* dp);

/**
 * Return true if aparam includes ghost atoms.
 * @since API version 24
 */
bool DP_DeepSpinModelDeviIsAParamNAll(DP_DeepSpinModelDevi* dp);

/**
 * Return true if the model supplies default frame parameters.
 * @since API version 26
 */
bool DP_DeepSpinModelDeviHasDefaultFParam(DP_DeepSpinModelDevi* dp);

/**
 * Return a copy of the status. Release it with DP_DeleteChar.
 * @since API version 24
 */
const char* DP_DeepSpinModelDeviCheckOK(DP_DeepSpinModelDevi* dp);

/** @} */

/**
 * @brief Dipole or polarizability model for single-frame inference.
 */
typedef struct DP_DeepTensor DP_DeepTensor;

DP_DeepTensor* DP_NewDeepTensor(const char* model);
/// The reserved argument must be NULL or empty.
DP_DeepTensor* DP_NewDeepTensorWithParam(const char* model,
                                         int gpu_rank,
                                         const char* reserved);
void DP_DeleteDeepTensor(DP_DeepTensor* dt);
/// Release the status string with DP_DeleteChar.
const char* DP_DeepTensorCheckOK(DP_DeepTensor* dt);
/// Return a space-separated copy of the type names in model order.
/// Free it with DP_DeleteChar.
const char* DP_DeepTensorGetTypeMap(DP_DeepTensor* dt);
double DP_DeepTensorGetCutoff(DP_DeepTensor* dt);
int DP_DeepTensorGetNumbTypes(DP_DeepTensor* dt);
int DP_DeepTensorGetOutputDim(DP_DeepTensor* dt);
int DP_DeepTensorGetNumbSelTypes(DP_DeepTensor* dt);
/// Borrow DP_DeepTensorGetNumbSelTypes(dt) indices in model type order,
/// including types whose tensor rows are zero. Do not modify or free
/// this array. It stays valid until the model is deleted.
int* DP_DeepTensorGetSelTypes(DP_DeepTensor* dt);

/**
 * @brief Evaluate a tensor and optional component-wise derivatives.
 *
 * Pass natoms Cartesian triples in angstroms and a row-major cell of nine
 * values, or NULL for a non-periodic frame. With a neighbor list, natoms
 * includes the final nghost images. The output width D is 3 for a dipole
 * and 9 for a row-major polarizability matrix.
 *
 * The library allocates *atomic with shape (natoms, D) and returns its
 * element count in *size. Rows follow input atom order. Ghost and
 * excluded rows are zero. Release this
 * array with DP_DeleteDouble or DP_DeleteFloat according to its precision.
 * The caller supplies the remaining buffers. Their shapes are (D) for
 * global_tensor, (D, natoms, 3) for force, (D, 9) for virial and
 * (D, natoms, 9) for atom_virial. Derivatives retain ghost contributions.
 * Pass NULL for unwanted outputs, including unavailable derivatives.
 * For each global tensor component, force and virial are its negative
 * derivatives with respect to atomic coordinates and cell deformation.
 * Force units are the component units per angstrom. Virial units match
 * the component. Return ghost contributions to their owners.
 *
 * Use a single MPI rank for message-passing tensor models with an
 * external list. Full-graph message passing also requires a complete
 * frame with no retained ghosts. Alternatively, pass a complete frame
 * and let the model construct the list.
 *
 * Check DP_DeepTensorCheckOK before reading the outputs. After a request
 * for unavailable derivatives, a tensor model can retry without them.
 * @{
 */
void DP_DeepTensorComputeTensor(DP_DeepTensor* dt,
                                int natoms,
                                const double* coord,
                                const int* atype,
                                const double* cell,
                                double** atomic,
                                int* size);
void DP_DeepTensorComputeTensorf(DP_DeepTensor* dt,
                                 int natoms,
                                 const float* coord,
                                 const int* atype,
                                 const float* cell,
                                 float** atomic,
                                 int* size);
void DP_DeepTensorComputeTensorNList(DP_DeepTensor* dt,
                                     int natoms,
                                     const double* coord,
                                     const int* atype,
                                     const double* cell,
                                     int nghost,
                                     const DP_Nlist* list,
                                     double** atomic,
                                     int* size);
void DP_DeepTensorComputeTensorNListf(DP_DeepTensor* dt,
                                      int natoms,
                                      const float* coord,
                                      const int* atype,
                                      const float* cell,
                                      int nghost,
                                      const DP_Nlist* list,
                                      float** atomic,
                                      int* size);
void DP_DeepTensorCompute(DP_DeepTensor* dt,
                          int natoms,
                          const double* coord,
                          const int* atype,
                          const double* cell,
                          double* global_tensor,
                          double* force,
                          double* virial,
                          double** atomic,
                          double* atom_virial,
                          int* size);
void DP_DeepTensorComputef(DP_DeepTensor* dt,
                           int natoms,
                           const float* coord,
                           const int* atype,
                           const float* cell,
                           float* global_tensor,
                           float* force,
                           float* virial,
                           float** atomic,
                           float* atom_virial,
                           int* size);
void DP_DeepTensorComputeNList(DP_DeepTensor* dt,
                               int natoms,
                               const double* coord,
                               const int* atype,
                               const double* cell,
                               int nghost,
                               const DP_Nlist* list,
                               double* global_tensor,
                               double* force,
                               double* virial,
                               double** atomic,
                               double* atom_virial,
                               int* size);
void DP_DeepTensorComputeNListf(DP_DeepTensor* dt,
                                int natoms,
                                const float* coord,
                                const int* atype,
                                const float* cell,
                                int nghost,
                                const DP_Nlist* list,
                                float* global_tensor,
                                float* force,
                                float* virial,
                                float** atomic,
                                float* atom_virial,
                                int* size);
/// Release a double-precision array returned by the library.
/// @since API version 34
void DP_DeleteDouble(double* data);
/// Release a single-precision array returned by the library.
/// @since API version 34
void DP_DeleteFloat(float* data);
/** @} */

/**
 * @brief Print the summary of DeePMD-kit, including the version and the build
 * information.
 * @param[in] c_pre The prefix to each line.
 */
extern void DP_PrintSummary(const char* c_pre);

/**
 * Return the build and runtime summary, or NULL on failure. Pass a
 * prefix for every line or NULL for no prefix. Free with DP_DeleteChar.
 * @since API version 34
 */
const char* DP_GetSummary(const char* prefix);

/**
 * @brief Read a file into a null-terminated buffer.
 * @param[in] c_model Path to the file.
 * @return The file contents or NULL on failure. Free with DP_DeleteChar.
 */
const char* DP_ReadFileToChar(const char* c_model);

/**
 * @brief Read a file, preserving embedded zeros and trailing whitespace.
 * @version 2
 * @param[in] c_model Path to the file.
 * @param[out] size File size in bytes on success. On failure, the negative
 * length of the error message in bytes. Both exclude the final null byte.
 * @return The file contents or error message. If size is NULL, failure
 * returns NULL. With a non-NULL size pointer, a NULL result indicates
 * allocation failure even when the reported size is zero. Free the
 * returned string with DP_DeleteChar.
 */
const char* DP_ReadFileToChar2(const char* c_model, int* size);

/**
 * @brief Select atom types in input order, including ghosts.
 * Invalid counts or missing input arrays yield zero counts. The mappings
 * are then unspecified.
 * @param[in] natoms The number of atoms.
 * @param[in] atype The atom types of all atoms.
 * @param[in] nghost The number of ghost atoms.
 * @param[in] nsel_type The number of selected atom types.
 * @param[in] sel_type The selected atom types.
 * @param[out] fwd_map Selected index per input atom, or -1 if excluded.
 * @param[out] nreal Total selected atoms, including nghost_real ghosts.
 * @param[out] bkw_map Original index per selected atom. Allocate natoms
 * slots or pass NULL to query nreal before allocating.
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
 * @brief Copy stride integers from input row i to output row fwd_map[i].
 * Skip negative indices. Unassigned rows are zero. When several input rows
 * select the same destination, the last row wins.
 * @param[in] in The input vector.
 * @param[in] fwd_map Output row index for each input row.
 * @param[in] stride Number of integers per row.
 * @param[in] nall1 The number of atoms in the input vector.
 * @param[in] nall2 Number of output rows.
 * @param[out] out Allocate nall2 * stride integers.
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
