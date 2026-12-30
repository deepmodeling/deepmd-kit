# Atomic electron populations

This page describes the [population input for titanium dioxide](../../examples/population/train/input_torch.json). Training and prediction for this task are unavailable in the command-line and Python inference interfaces. See the {ref}`DeepPopulation paper <cite-deeppopulation>` for an application to small-polaron transport.

## Data and output format

Store `atomic_population.npy` in each `set.*` directory with shape `(nframes, natoms, 2)`. The last dimension holds the $\alpha$ and $\beta$ populations in that order. Keep atoms in coordinate order. The `DeepPopulation.eval` result is a one-element tuple containing an array of the same shape.

## Fitting network and loss

The `population` fitting network predicts two channels per atom. Use `population` for the loss as well. For atom $i$, let $\sigma_i=(n_{i\alpha}, n_{i\beta})$ be the channel populations and $s_i=n_{i\alpha}-n_{i\beta}$ their difference. Each frame has totals $N_\alpha=\sum_i n_{i\alpha}$, $N_\beta=\sum_i n_{i\beta}$ and $S=\sum_i s_i$. Exclude virtual and masked atoms from these sums.

For one frame with $N$ contributing atoms, the absolute-error objective is

```math
\mathcal{L} =
\lambda_\alpha |\Delta N_\alpha| + \lambda_\beta |\Delta N_\beta|
+ \lambda_S |\Delta S|
+ \frac{1}{N}\sum_i\left(\lambda_s |\Delta s_i|+
\lambda_\sigma \|\Delta \sigma_i\|_1\right).
```

Here $\Delta$ denotes prediction minus reference. The prefactor suffixes `pop_alpha_total`, `pop_beta_total`, `spin_total`, `spin` and `pop` correspond to the five terms in order. `start_pref_*` and `limit_pref_*` specify their initial and limiting weights. The `loss_func` field accepts `mae`, `smooth_mae` or `rmse`.

```json
{
  "model": {
    "fitting_net": {
      "type": "population"
    }
  },
  "loss": {
    "type": "population",
    "start_pref_spin": 1,
    "limit_pref_spin": 1,
    "start_pref_spin_total": 1,
    "limit_pref_spin_total": 1,
    "start_pref_pop": 1000,
    "limit_pref_pop": 1,
    "start_pref_pop_alpha_total": 1,
    "limit_pref_pop_alpha_total": 1,
    "start_pref_pop_beta_total": 1,
    "limit_pref_pop_beta_total": 1,
    "loss_func": "mae",
    "metric": [
      "mae"
    ]
  }
}
```
