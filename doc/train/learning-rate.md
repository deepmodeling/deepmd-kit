# Choose a learning-rate schedule

Set the top-level {ref}`learning_rate <learning_rate>` in the training input. Choose a positive `start_lr`. Specify the target as an absolute `stop_lr` or as `stop_lr_ratio` times `start_lr`. For example, with a starting rate of 0.001, the ratio 0.001 gives a target of 0.000001. If both target fields are absent, the training input uses `5e-8`.

| Schedule                              | When to use it                                               | Main control                                                                          |
| ------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------- |
| {ref}`exp <learning_rate[exp]>`       | Reduce the rate by a constant factor per interval.           | Set the interval with `decay_steps`. Use `smooth` to change the rate on every update. |
| {ref}`cosine <learning_rate[cosine]>` | Decrease the rate smoothly with a small slope at either end. | Training length sets the decay duration.                                              |
| {ref}`wsd <learning_rate[wsd]>`       | Keep the rate constant after warmup and decay near the end.  | `decay_phase_ratio` selects the final fraction of training.                           |

## Read the rate for a step

The `lr` column in `lcurve.out` reports the rate used on that batch. The schedule starts at index $k=0$ and advances after each successful update. If all $T$ steps succeed, the final batch uses $k=T-1$. A target defined at $k=T$ can therefore differ from the last printed rate.

The {download}`water input <../../examples/quickstart/dpa4c.json>` uses exponential decay over two steps with an interval of one. The rate starts at $10^{-3}$ and the target is $10^{-4}$. The per-update factor is $\sqrt{0.1}$, so the second step uses approximately $3.16\times10^{-4}$. The curve prints this as `3.2e-04`.

[Restarting](/skills/deepmd-train/references/restart.md#resume-with-the-same-samples) uses the saved schedule position. Keep the original run length and settings to reproduce the schedule. Changing the number of processes preserves the schedule position and resets sampling.

## Add a warmup

For any schedule, choose `warmup_steps` or `warmup_ratio`. A ratio gives $W=\lfloor T\,\mathrm{warmup\_ratio}\rfloor$ warmup steps. Leave at least one step after warmup. For instance, the following `learning_rate` value uses 500 warmup steps in a 10,000-step run and starts at one tenth of the peak rate.

```json
{
  "type": "cosine",
  "start_lr": 0.001,
  "stop_lr_ratio": 0.001,
  "warmup_ratio": 0.05,
  "warmup_start_factor": 0.1
}
```

Let $a$ denote `start_lr`, $b$ the target and $f$ the `warmup_start_factor`. During warmup, $0\le k<W$, the rate is $a[f+(1-f)k/W]$. With warmup enabled, the default $f=0$ gives a zero first rate. After warmup, use $t=k-W$ and $D=T-W$ in the formulas below.

## Exponential decay

For the effective decay interval $s$ and factor $r$, the rate is

```math
\eta(t)=\max(b, a r^{q}),\qquad
q=\begin{cases}
\lfloor t/s\rfloor & \text{stepped},\\
t/s & \text{smooth}.
\end{cases}
```

By default the schedule is stepped. Set `smooth` to `true` for a fractional exponent. Set `decay_rate` to a factor in $(0,1]$ to choose $r$ directly. Otherwise the schedule derives

```math
r=\left(\frac{\max(b,\min(a,10^{-10}))}{a}\right)^{s/D}.
```

To keep the interval you specify, choose {ref}`decay_steps <learning_rate[exp]/decay_steps>` below the number of post-warmup steps $D$ or set `decay_rate` explicitly.

## Cosine decay

The cosine schedule uses the full post-warmup interval. With normalized progress $u=t/D$, its rate is

```math
C(u)=b+\frac{a-b}{2}\left(1+\cos(\pi u)\right).
```

## Warmup, stable rate and final decay

For `wsd`, choose a positive target. The final decay occupies the fraction `decay_phase_ratio` of the total run, rounded down to whole steps and bounded between one step and $D$. For example, this `learning_rate` value in a 10,000-step run reserves 500 steps for warmup, 8,500 steps at the peak rate and 1,000 steps for decay.

```json
{
  "type": "wsd",
  "start_lr": 0.001,
  "stop_lr": 1e-06,
  "warmup_steps": 500,
  "decay_phase_ratio": 0.1,
  "decay_type": "inverse_linear"
}
```

Let $L$ be the final decay length. The rate stays at $a$ until $t=D-L$. During the final phase, set $u=(t-D+L)/L$. The `decay_type` chooses the interpolation.

| Value            | Rate              |
| ---------------- | ----------------- |
| `inverse_linear` | $1/[(1-u)/a+u/b]$ |
| `linear`         | $(1-u)a+ub$       |
| `cosine`         | $C(u)$            |

## Optimizer

Choose {ref}`Adam <optimizer[Adam]>`, {ref}`AdamW <optimizer[AdamW]>` or {ref}`HybridMuon <optimizer[HybridMuon]>` under `optimizer.type`. For the Adam optimizers, `adam_beta1` and `adam_beta2` govern the running estimates of the first and second moments. `weight_decay` adds an L2 penalty in Adam. AdamW applies weight decay separately from the gradient update.

The exponential schedule description is adapted from Zeng et al. {cite:p}`Zeng_JChemPhys_2023_v159_p054801` under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
