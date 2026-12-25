# Long-range latent charges {{ pytorch_icon }}

> [!NOTE]
> **Supported backends**: PyTorch Exportable {{ pytorch_icon }} (`dp --pt-expt`)

A short-range model sees each atom only through the neighbors within its
cutoff. Interactions that decay slowly with distance, such as those between
charged groups of a molecule, therefore escape it. The long-range module adds
such an interaction to the energy of a standard model. A second network reads
the same descriptor as the energy fitting and predicts per-atom _latent
charges_, and every pair of atoms of a system interacts through those charges:

```math
E = \sum_i E_i^{\text{SR}} + k_e \sum_{i<j} \sum_{c=1}^{C} q_i^c q_j^c\, K(r_{ij}),
```

where $E_i^{\text{SR}}$ is the atomic energy of the fitting, $q_i^c$ is the
charge of atom $i$ in channel $c$ (in units of the elementary charge),
$K(r)$ is the interaction kernel in Å⁻¹, and $k_e = 14.3996$ eV Å is the
Coulomb constant. Every channel interacts through the same kernel.

For a non-periodic system, the sum runs over the distinct pairs of each frame:
it has no self term, and no periodic image. For a periodic system (with
`periodic: true`, see below) the kernel is summed over the images of the cell
as well, in reciprocal space.

The charges depend on the atomic environments, so forces and virials, which
are obtained by differentiating the energy, include the response of the
charges to the positions as well as the direct dependence of the kernel on
the distance. Every atom carries half of the interaction of its charges with
all others, so the atomic energies still sum to the energy of the frame. Every quantity
derived from the model sees the complete energy: training, `dp test`, the
output-bias statistics and change-bias, the Hessian, and a linear
composition of models.

> [!WARNING]
> The sum covers complete systems. Without `periodic: true`, a periodic cell
> is rejected. The cost of the non-periodic sum grows with the square of the
> number of atoms of a frame.

## Configuration

The module is a `long_range` section of an energy model, beside the
descriptor and the fitting. It is available in the pt-expt backend with the
[DPA4](./dpa4.md) descriptor, whose model section sets `"type": "dpa4"`, and
with the [DPA4C](./dpa4c.md) descriptor:

```json
"model": {
    "type_map": ["C", "H", "O"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 6.0
    },
    "fitting_net": {
        "neuron": [128, 128, 128]
    },
    "long_range": {
        "type": "latent_charge",
        "channels": 1,
        "kernel": {
            "type": "les",
            "alpha": 1.0
        },
        "charge_constraint": {
            "source": "neutral"
        }
    }
}
```

The charge network,
{ref}`charge_net <model[standard]/long_range[latent_charge]/charge_net>`,
takes the frame and atomic parameters of the energy fitting and follows its
activation function, skip connection and precision unless they are set; its
seed defaults to one derived from the seed of the fitting.
Its width is set by
{ref}`neuron <model[standard]/long_range[latent_charge]/charge_net/neuron>`.

### Kernels

{ref}`kernel <model[standard]/long_range[latent_charge]/kernel>` selects the
interaction of the charges, `les` by default. Both kernels are trained with
the model unless their `trainable` option is false, and their widths stay
positive throughout training.

- `les`: $K(r) = \mathrm{erf}(\alpha r)/r$, the interaction of two Gaussian
  charge clouds. It approaches $1/r$ beyond a few $1/\alpha$ and stays finite,
  $2\alpha/\sqrt{\pi}$, at contact. The inverse width $\alpha$ is set by
  {ref}`alpha <model[standard]/long_range[latent_charge]/kernel[les]/alpha>`.
- `sog`: $K(r) = \sum_m a_m \exp(-r^2/2\sigma_m^2)$, a sum of Gaussians whose
  amplitudes $a_m$ may take either sign. The widths are given by
  {ref}`width <model[standard]/long_range[latent_charge]/kernel[sog]/width>`
  or default to a geometric sequence, and the amplitudes by
  {ref}`amplitude <model[standard]/long_range[latent_charge]/kernel[sog]/amplitude>`,
  which explicit widths require. The default amplitudes,
  $a_m = \sqrt{2/\pi}\,\ln b/\sigma_m$ for the ratio $b$ of consecutive
  widths, discretize $1/r$: with the default widths the kernel stays finite,
  $0.46$ Å⁻¹, at contact, and its radial force between fixed charges stays
  within 0.4% of that of $1/r$ from 6.5 Å to 150 Å. It differs from $1/r$
  there by a nearly constant offset $C \approx 1.3 \times 10^{-3}$ Å⁻¹, which
  exerts no force between fixed charges. The charges respond to the positions,
  however, and through them the offset adds
  $-k_e C \sum_c (Q_c^2 - \sum_i (q_i^c)^2)/2$ to the energy of a frame, with
  $Q_c$ the total charge of channel $c$, which the response of the charges
  turns into a force. Below about 5 Å the kernel falls short of $1/r$ by more
  than $C$, by 0.12 Å⁻¹ at 2 Å.

Several charge channels, set by
{ref}`channels <model[standard]/long_range[latent_charge]/channels>`, let
the model represent interactions that one charge per atom cannot.

### Periodic systems

With
{ref}`periodic <model[standard]/long_range[latent_charge]/periodic>` enabled,
a frame given a cell is evaluated over the images of the cell. The sum
converges in reciprocal space, where the Fourier transform of the kernel,

- `les`: $\hat K(\mathbf{k}) = (4\pi/k^2)\, e^{-k^2/4\alpha^2}$, or
- `sog`: $\hat K(\mathbf{k}) = \sum_m a_m (2\pi)^{3/2} \sigma_m^3\, e^{-\sigma_m^2 k^2/2}$,
  which with the default amplitudes approaches the Coulomb transform
  $4\pi/k^2$,

decays like a Gaussian. Over the wave numbers $\mathbf{k} = 2\pi B^{-1}
\mathbf{n}$, $\mathbf{n} \in \mathbb{Z}^3 \setminus \{\mathbf{0}\}$, of a cell
$B$ whose rows are the lattice vectors,

```math
E = k_e \left[\frac{1}{2V}\sum_{\mathbf{k}\neq\mathbf{0}} \sum_{c=1}^{C}
\hat K(\mathbf{k})\, |\hat\rho_c(\mathbf{k})|^2
- \frac{1}{2} K(0) \sum_{i,c} (q_i^c)^2 \right],
\qquad \hat\rho_c(\mathbf{k}) = \sum_i q_i^c e^{i\mathbf{k}\cdot\mathbf{r}_i},
```

with the cell volume $V$ and the kernel value at contact $K(0)$, whose term
removes the interaction of every charge with itself. The
$\mathbf{k}=\mathbf{0}$ mode is dropped, the tin-foil convention, which places
a uniform neutralizing background under a channel with a net charge. The
wave-number cutoff $k_{max}$ is where the weight of the slowest-decaying mode
falls below
{ref}`kspace_tolerance <model[standard]/long_range[latent_charge]/kspace_tolerance>`,
so the truncation converges exponentially; it follows the kernel as it trains,
unless
{ref}`decouple_k_grid <model[standard]/long_range[latent_charge]/decouple_k_grid>`
keeps the cutoff of the initial kernel.

{ref}`k_grid_mode <model[standard]/long_range[latent_charge]/k_grid_mode>`
selects how training evaluates the sum:

- `pme`, the default: by the smooth particle-mesh Ewald method. The charges
  are spread with B-splines of order
  {ref}`pme_order <model[standard]/long_range[latent_charge]/pme_order>` to a
  mesh that resolves every cell of the batch at
  {ref}`pme_spacing <model[standard]/long_range[latent_charge]/pme_spacing>`,
  whose transform gives the sum; the cost grows nearly linearly with the
  number of atoms. By default the mesh spacing is the largest spacing that
  reaches {ref}`pme_accuracy <model[standard]/long_range[latent_charge]/pme_accuracy>`
  under the measured reciprocal-energy error law (`|dE| / |E_k|`,
  `pme_accuracy_metric: "energy"`) of `deepmd.dpmodel.long_range.grid_rule`,
  giving one consistent grid for both `ad` and `ik` force modes; set
  {ref}`pme_accuracy_metric <model[standard]/long_range[latent_charge]/pme_accuracy_metric>`
  to `"force"` to size against the measured force-relative law for the
  selected mesh backend, spline order, and force mode. An explicit
  {ref}`pme_spacing <model[standard]/long_range[latent_charge]/pme_spacing>` is
  used when `pme_accuracy` is left at its default, while an explicit
  `pme_accuracy` wins over `pme_spacing`.
- `ragged`: over the wave numbers of every frame within $k_{max}$, listed for
  every batch; their number grows with the volume of the cell.
- `fixed`: over one integer grid shared by the frames of a batch, sized by the
  largest cell of the data statistics or by
  {ref}`k_grid_bounds <model[standard]/long_range[latent_charge]/k_grid_bounds>`;
  a frame whose cell needs a wave number beyond the grid is truncated to it,
  with a warning.

A frozen model evaluates every periodic frame on the mesh of its cell,
whatever its training mode, so a model trained in another mode can differ
from its frozen form by the accuracy of the mesh. Forces and virials hold the
complete periodic term, and a model with `periodic: true` still evaluates
non-periodic frames by the direct sum. In a `linear_ener` composition, a
sub-model whose module serves periodic systems takes no other sub-model with
a long-range module beside it.

### Total charge

{ref}`charge_constraint <model[standard]/long_range[latent_charge]/charge_constraint>`
shifts one channel uniformly over the atoms of every frame so that it sums to
the total charge of the frame. The total charge is zero (`neutral`), the
charge of the frame charge/spin condition of the descriptor (`charge_spin`),
or a column of the frame parameters (`fparam`); a frame without the input
takes its default. The constrained channel then carries the total charge,
while the other channels remain free. Without the section, no channel is
constrained.

### Exclusions

Pairs in `pair_exclude_types` interact neither through the descriptor nor
through the long-range module. Use `descriptor.exclude_types` to exclude pairs
only from the neural network and retain ZBL and long-range interactions.
To preserve whole-model exclusions from older DPA4/SeZM configurations,
move these pairs to `pair_exclude_types`. In an explicit `linear_ener` composition, put
`pair_exclude_types` on the composition: its children share one neighbor
graph and one long-range pair topology. The reciprocal-space sum of a periodic
system is global and excludes no pair, so `pair_exclude_types` is not
supported with a module that serves periodic systems, nor
`atom_exclude_types` with any long-range module.

## Training and inference

Training uses the usual energy loss; see
[training energy models](train-energy.md). With `enable_compile`, the
long-range interaction is part of the compiled model: the pairs, the wave
numbers or the mesh of each batch are built outside the compiled region and
enter it as inputs of dynamic size. Compiled training of a periodic model in
the `pme` mode on the CPU requires PyTorch 2.13 or later.

The SOG kernel can be held fixed while the rest of the model warms up, then
trained with its own learning-rate ramp via the optimizer options
`long_range_kernel_train_start_step`, `long_range_kernel_lr_scale`,
`long_range_kernel_lr_scale_start`, and `long_range_kernel_lr_ramp_steps` (or
`long_range_kernel_lr_ramp_frac`).

`dp --pt-expt freeze` exports the model, long-range module included, to
`.pt2` or `.pte`, and `dp --pt-expt compress` compresses its descriptor into a
`.pt2` archive while the networks of the long-range module stay as they are.
Freezing a model with `periodic: true` to `.pt2` requires PyTorch 2.12 or
later, except for a model that the dedicated operator described below
evaluates, whose mesh the operator transforms.
A trained checkpoint (`.pt`) and the frozen model are evaluated by `dp test`
and the Python inference interface; the C++ interface and LAMMPS, with
`pair_style deepmd` and `pair_style deepmd/kk`, read the `.pt2` archive.
A DPA4 model keeps the long-range module on its graph lower. The archive
records the required topology names and parameters. The Python and C++
inference interfaces use this metadata to build the topology inputs for each
frame before calling the graph lower. A DPA4 descriptor is not compressed,
so the compressed deployment and its dedicated operator do not apply.
Since the sum covers the complete system, LAMMPS runs a model whose module
serves no periodic system with non-periodic boundaries (`f`, `s` or `m`) in
every dimension, and a model with `periodic: true` with boundaries periodic in
every dimension or in none. Several models given to `pair_style deepmd` for
the model deviation evaluate a non-periodic system together only when every
one of them carries a long-range module. A model evaluated by the dedicated
CUDA operator described below — a compressed DPA4C model or a compact-canonical
DPA4 (`dpa_canonical`) model frozen for a CUDA device — also runs on several
MPI ranks: every rank gathers the positions and charges of the atoms of all
ranks over MPI and evaluates its own atoms against all of them, so that the
ranks share the cost of the direct sum, while each evaluates the mesh of a
periodic system whole (or by z-slab when `SOG_MIDTOWN_SLAB=1`). This requires
DeePMD-kit built with MPI. Any other model that is not operator-eligible (such
as an uncompressed DPA4C model) runs on a single rank, and `pair_style deepmd/kk` evaluates such non-operator models on non-periodic systems only. For periodic DPA4 with `pair_style deepmd`, enable the atom map with `atom_modify map yes` so the graph can map ghost images to their owners. For the C++ neighbor-list interface, provide the same mapping in `InputNlist.mapping`.

Compressing a descriptor conditioned on `charge_spin` specializes the model
to one charge state at a time, and a constraint that reads its total charge
from `charge_spin` follows the same state. The compressed archive serves any
charge state: the Python interface applies the state of each call, and LAMMPS
the one given by the `charge_spin` keyword of `pair_style deepmd`.

A compressed DPA4C model frozen for a CUDA device evaluates the long-range
term on the GPU: a non-periodic system with memory that grows linearly with
the number of atoms and time that grows with their square, and a periodic
system on the mesh of its cell. This covers the `les` kernel and the `sog`
kernel of up to 32 Gaussians, with up to 8 charge channels, B-splines of order
up to 12, a charge network without frame or atomic parameters, and no
`pair_exclude_types`. Any other model, like an uncompressed one, evaluates a
non-periodic system with memory that grows with the square of the number of
atoms. A module with one charge channel and a charge network in `float32` with
`tanh` or `silu` hidden layers whose widths are multiples of four and without
`resnet_dt`, which the defaults give in a compressed model, runs faster still.
For a bridged DPA4C model, this single-channel operator also evaluates the
analytical pair potential in the descriptor's edge scan. A single-block
bridged model with an incompatible charge network uses the graph lower on
one rank. A DPA4C model with several message-passing blocks requires the fused
operator for compressed CUDA deployment; otherwise freeze it uncompressed.

The following are not supported for a model with a long-range module:
multi-rank (domain-decomposed) inference of a model that the dedicated
operator does not evaluate (such as an uncompressed DPA4C model or a model
outside the operator eligibility limits above), spin models, and the tabulated
ZBL potential.

Short-range bridging (`bridging_method`) combines with the module. The
composition uses the neighbor graph for the local energy and the analytical
pair term, while the long-range module still includes interactions beyond the
descriptor cutoff.

### Mesh backends, force modes, and distributed z-slab solve

The CUDA operator `deepmd::latent_charge_sum` selects its periodic mesh solver with
{ref}`mesh_backend <model[standard]/long_range[latent_charge]/mesh_backend>`:
`bspline` (default) for smooth particle-mesh Ewald, `midtown` for the CubeS2
splines and cuFFT solver of SOG-Net, or `quads` for the separable QuadS stencil.
The `midtown` and `quads` solvers serve the `sog` kernel with one charge
channel. Its force is differentiated according to
{ref}`force_mode <model[standard]/long_range[latent_charge]/force_mode>`: `ad`
(default) differentiates the assignment weights (exact gradient of the mesh
energy), while `ik` differentiates the potential in Fourier space (`midtown`
and `quads` only).

Across MPI ranks, both compressed DPA4C and compact-canonical DPA4 (`dpa_canonical`)
archives evaluate multi-rank domains in `pair_style deepmd` and
`pair_style deepmd/kk`, refreshing ghost features through `DP_HaloExchange` when
`DP_DeepPotCanonicalGraphRequiresHalo` holds and passing the source CSR when
`DP_DeepPotCanonicalGraphRequiresSourceCSR` holds. By default each rank
evaluates a replicated periodic mesh; setting `SOG_MIDTOWN_SLAB=1` (with one GPU
per rank and DeePMD-kit built with MPI and NCCL) switches periodic solves to the
pencil/z-slab distributed FFT (`SOG_SLAB_IK=1` enables `ik` force differentiation
on the slab path).
