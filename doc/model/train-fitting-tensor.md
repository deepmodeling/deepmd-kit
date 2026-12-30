# Fit dipoles and polarizabilities

Choose `dipole` for a vector and `polar` for a polarizability matrix. The [dipole](../../examples/water_tensor/dipole/dipole_input.json) and [polarizability](../../examples/water_tensor/polar/polar_input.json) examples include small water datasets with both atomic and frame labels.

## Theory

To represent the first-order tensorial properties (i.e. vector properties), we let the fitting network, denoted by $\mathcal F_{1}$, output an $M$-dimensional vector; then we have the representation,

```math
(T_i^{(1)})_\alpha =
\frac{1}{N_c}
\sum_{j=1}^{N_c}\sum_{m=1}^M (\mathcal G^i)_{jm} (\mathcal R^i)_{j,\alpha+1}
(\mathcal F_{1}(\mathcal D^i))_m, \ \alpha=1,2,3.
```

We let the fitting network $\mathcal F_{2}$ output an $M$-dimensional vector, and the second-order tensorial properties (matrix properties) are formulated as

```math
(T_i^{(2)})_{\alpha\beta} =
\frac{1}{N_c^2}
\sum_{j=1}^{N_c}\sum_{k=1}^{N_c}\sum_{m=1}^M
(\mathcal G^i)_{jm}
(\mathcal R^i)_{j,\alpha+1}
(\mathcal R^i)_{k,\beta+1}
(\mathcal G^i)_{km}
(\mathcal F_{2}(\mathcal D^i))_m,
\ \alpha,\beta=1,2,3,
```

where $\mathcal{G}^i$ and $\mathcal{R}^i$ can be found in [`se_e2_a`](./train-se-e2-a.md).
Thus, the tensor fitting network requires the descriptor to have the same or similar form as the DeepPot-SE descriptor.
$\mathcal{F}_1$ and $\mathcal F_2$ are the neural network functions.
The total tensor $\boldsymbol{T}$ (total dipole $\boldsymbol{T}^{(1)}$ or total polarizability $\boldsymbol{T}^{(2)}$) is the sum of the atomic tensor:

```math
    \boldsymbol{T} = \sum_i \boldsymbol{T}_i.
```

The tensorial models can be used to calculate IR spectrum and Raman spectrum.[^1]

## Fitting network

Set `model.fitting_net.type` to `"dipole"` or `"polar"`. Use {ref}`atom_exclude_types <model/atom_exclude_types>` to set contributions of selected atom types to zero. With `type_map` set to `["O", "H"]`, the following settings assign the dipole to oxygen sites.

```json
{
  "model": {
    "atom_exclude_types": [
      1
    ],
    "fitting_net": {
      "type": "dipole",
      "neuron": [
        100,
        100,
        100
      ],
      "resnet_dt": true,
      "seed": 1
    }
  }
}
```

## Labels and loss

Store one vector or matrix per frame for global labels and one per atom for atomic labels. Keep the full atom order, including zero entries for excluded atoms. Flatten matrices in row-major order (`XX XY XZ YX YY YZ ZX ZY ZZ`).

| Fitting  | Global file          | Atomic file                 | Components |
| -------- | -------------------- | --------------------------- | ---------- |
| `dipole` | `dipole.npy`         | `atomic_dipole.npy`         | 3          |
| `polar`  | `polarizability.npy` | `atomic_polarizability.npy` | 9          |

The `tensor` loss combines global and atomic errors. Set {ref}`pref <loss[tensor]/pref>` for global labels and {ref}`pref_atomic <loss[tensor]/pref_atomic>` for atomic labels. Set a weight to zero to omit that term. At least one term must be active.

```json
{
  "loss": {
    "type": "tensor",
    "pref": 1.0,
    "pref_atomic": 1.0
  }
}
```

A training set can mix systems with global labels and systems with atomic labels. A missing label does not represent a zero reference value.

## Train the model

From the source directory, run the dipole example with

```bash
cd examples/water_tensor/dipole
dp train dipole_input.json
```

For polarizability, run `dp train polar_input.json` from `examples/water_tensor/polar`.

[Freeze the model](../freeze/freeze.md) to `.pt2` for inference.
Use [DeepTensor](../inference/cxx.md#dipoles-and-polarizabilities) in C or C++
or [`compute deeptensor/atom`](../third-party/lammps-command.md#compute-deeptensoratom)
in LAMMPS.

[^1]: This section is built upon Jinzhe Zeng, Duo Zhang, Denghui Lu, Pinghui Mo, Zeyu Li, Yixiao Chen, Marián Rynik, Li'ang Huang, Ziyao Li, Shaochen Shi, Yingze Wang, Haotian Ye, Ping Tuo, Jiabin Yang, Ye Ding, Yifan Li, Davide Tisi, Qiyu Zeng, Han Bao, Yu Xia, Jiameng Huang, Koki Muraoka, Yibo Wang, Junhan Chang, Fengbo Yuan, Sigbjørn Løland Bore, Chun Cai, Yinnian Lin, Bo Wang, Jiayan Xu, Jia-Xin Zhu, Chenxing Luo, Yuzhi Zhang, Rhys E. A. Goodall, Wenshuo Liang, Anurag Kumar Singh, Sikai Yao, Jingchao Zhang, Renata Wentzcovitch, Jiequn Han, Jie Liu, Weile Jia, Darrin M. York, Weinan E, Roberto Car, Linfeng Zhang, Han Wang, [J. Chem. Phys. 159, 054801 (2023)](https://doi.org/10.1063/5.0155600) licensed under a [Creative Commons Attribution (CC BY) license](http://creativecommons.org/licenses/by/4.0/).
