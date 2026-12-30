# Compress a model

Compression tabulates eligible embedding networks so that an inference program can evaluate an interpolating polynomial for each scalar input {cite:p}`Lu_JChemTheoryComput_2022_v18_p5555`. The descriptor, device and output format determine whether the program uses the tables. Keep the original weights and compare predictions before timing a simulation.

## Choose a compatible model

| Model and destination                                                                                                    | Effect of compression                                                                                                                               |
| ------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| A portable model such as SE-A that supports tabulation in NumPy                                                          | NumPy evaluates the tabulated embeddings                                                                                                            |
| A bounded-neighborhood export (`.pte` or `.pt2`) or a [DPA-2](../model/representations/dpa2.md#model-compression) export | The archive stores tables for conversion. Its inference program evaluates the original embedding networks                                           |
| A full-neighborhood [DPA-1](../model/representations/dpa1.md#model-compression) export                                   | The program uses the tables with zero attention layers. With attention, it evaluates the original networks and stores the type table for conversion |
| A [DPA4C](../model/representations/dpa4c.md#check-whether-the-model-can-be-compressed) export                            | The archive includes radial tables. The inference program uses them when the model and target support table lookup                                  |

For multi-block DPA4C, check the target before export.

- On CPU, an energy model without charge conditioning evaluates the original network. If the model uses charge conditioning, freeze without compression.
- On NVIDIA GPUs, compression requires `.pt2` and `--lower-kind auto` when freezing.

Compression preserves the selected neighborhood. [DPA4 and DPA4.5](../model/representations/dpa4.md) do not support this operation. For eligible checkpoints, add `--compress` to [`dp freeze`](freeze.md) to tabulate while exporting. Select the task at freeze time for a multi-task checkpoint.

## Tabulate an existing model

Without an output suffix, `dp compress` keeps the input archive format (`.pt2` or `.pte`) and writes `.dp` for a portable model. Specify `.pt2` to build a compiled package from a `.pte` archive.

From the `water` directory of the {ref}`water example <water-example>`, use the uncompressed package from the DPA4C Nano run. The command writes a separate compiled package for the current device.

```sh
dp compress -i model.pt2 -o compressed.pt2
dp test -m compressed.pt2 -s datasets/water/tiny -n 1
```

Compare the [test errors](../test/test.md) with those from the original archive. Check both against the {ref}`first-frame CPU errors <water-rmse>`. Before deployment, compare energy, force and virial components directly on representative configurations, including short interatomic distances.

For portable files, use `.dp`, `.yaml` or `.yml` for both input and output. This requires a descriptor that supports tabulation in NumPy. For DPA4C, SE-T and SE-T with type embeddings, generate tables from a checkpoint or frozen archive.

## Set the table range and spacing

DPA4C tabulates its radial functions from zero to the cutoff. The `--step` value gives the uniform spacing in Å. The default is 0.01 Å. No training data are needed.

Some descriptors use the minimum neighbor distance in the training data to bound the embedding input. If the model lacks this statistic, pass the training configuration to `-t` and keep the training data accessible. For a multi-task run, use a single-task configuration with the data and type map of the exported task.

For a `.pte` or `.pt2` source, combine `--recompute-min-nbor-dist` with `-t` to measure the distance again. Models with analytically bounded inputs do not need this measurement.

For smooth edition descriptors, `--step` sets the base spacing $s$ in the scalar embedding input. A finer grid increases table memory. The coarse region extends the table past the training range. Its outer bound is set by `--extrapolate`. The defaults are $s=0.01$ and a factor of 5.

| Embedding                                 | Fine spacing | Coarse spacing |
| ----------------------------------------- | ------------ | -------------- |
| Radial, including `se_e2_a` and `se_e2_r` | $s$          | $10s$          |
| Angular, including `se_e3`                | $10s$        | $100s$         |

For angular inputs the coarse grid extends both ends of the fine range. Outside the table, smooth edition models extrapolate along the tangent at the nearest endpoint. The `--frequency` option records a value in the table metadata without enabling periodic range checks. Consult the [command reference](../cli.rst) for compression options.

## How interpolation works

For each output component $y$ of the scalar embedding network, tabulation records a quintic polynomial on each interval $[x_l,x_{l+1})$. With $t=x-x_l$ and $h=x_{l+1}-x_l$, the polynomial is

```math
p_l(t) = y(x_l) + y'(x_l)t + \tfrac12 y''(x_l)t^2
       + a_3 t^3 + a_4 t^4 + a_5 t^5.
```

The remaining three coefficients solve $p_l(h)=y(x_{l+1})$, $p_l'(h)=y'(x_{l+1})$ and $p_l''(h)=y''(x_{l+1})$. Adjacent polynomials therefore match in value, slope and curvature. Between knots the interpolation is approximate.

A fused implementation can combine interpolation with the next matrix product. For [SE-A](../model/representations/se-e2-a.md), the product $\mathcal G^\mathsf{T}\mathcal R$ is a sum of outer products of the embedding and environment rows. Accumulating a row as soon as it is evaluated avoids storing the entire embedding matrix. The performance benefit depends on the actual inference program and hardware.

This explanation is adapted from Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
