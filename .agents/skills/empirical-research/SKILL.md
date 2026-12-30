---
name: empirical-research
description: Investigate a DeePMD-kit regression, compare competing designs, or substantiate a numerical, compilation or performance claim. Use when an observation could change the implementation decision.
---

# Empirical work in DeePMD-kit

Focus on the observation that would reverse the decision. For a review,
use available artifacts and authorized read-only checks. Keep experiments
within the task's permissions and compute budget.

## Isolate the decision

1. State the claim, the strongest plausible alternative and one observable
   on which they disagree. Find the relevant owner and acceptance criterion.
1. Check the implementation, input and loaded artifact. Reuse trustworthy
   results when they match the revision, build, device and path in question.
   Explain any mismatch that limits the conclusion.
1. Run the least expensive discriminating check. For a defect, preserve a
   failing case and repeat it after the fix. For an algorithm change, compare
   against an independent physical or numerical reference. Confirm what ran.
1. Expand only along dimensions that can change the conclusion. Combine
   related regressions after integration. Stop when the competing explanation
   is resolved or the limitation is clear.

## Choose an informative control

- **Model or graph change.** Hold weights and geometry fixed. Compare selected
  neighbors and ownership before comparing energies. Verify the precision
  of coordinates, cells and query points at selection. Test exclusions at the
  last occupied slot against each consumer's own reference. For an image tie,
  compare the exact tie and a small displacement on each side.
- **Implementation retirement.** Capture the original input, weights, masks,
  output axes and a nontrivial gradient before removing the reference.
  Record enough information to reproduce it independently. Verify an axis
  convention or derivative with a second method when the source is ambiguous.
- **Gradient change.** Isolate the loss term, the expected nonzero response
  and the parameter group it must reach. Compare eager and compiled paths.
  For finite differences, control stochastic layers after sharing and rebuild
  the geometry at each displacement. Vary step size when rounding and
  truncation compete. For a composite potential, compare gradients by
  parameter owner. Interrupting one term's parameter dependence must fail
  the check even when the predicted forces and curvature remain identical.
- **Training change.** Start from the same original checkpoint and consumed
  sample. Distinguish a mismatch in forward evaluation, gradients, optimizer
  state or the first update. For shared tasks, run one task, switch to
  another and repeat the first with fixed weights. Compare each with its
  isolated execution. An inactive head may legitimately have no gradient.
  For a transferred energy head, compare an untrained prediction and its forces
  before any fitting step can compensate for a missing contribution.
- **Native or deployment change.** Confirm the loaded library, device and
  selected implementation. Freeze each revision from the same weights when
  export changes. Exercise the downstream consumer. Change one dependency
  of a cached layout while preserving its size and compare with a fresh
  session. For simulation neighbor lists, change a single pair cutoff while
  keeping the maximum cutoff fixed. Check strides, ownership and stream
  ordering when shape and dtype agree but results differ.
- **Speed or memory claim.** Check numerical parity first. Match hardware,
  precision, requested fields, batch and graph workload. Separate compilation
  and warm-up. Interleave repeated measurements where practical. Account for
  asynchronous execution at measurement boundaries. Compare equivalent memory
  metrics. Capture numerical snapshots separately from timings. A hook can
  change allocator reuse and CUDA Graph replay long after removal. Check
  replay counts with and without instrumentation before attributing a change
  to a kernel.

## Keep evidence proportionate

If a fast implementation skipped an output or ran a fallback, discard the
comparison. If the effect lies inside normal variation, report it as
inconclusive. Do not optimize noise. Treat a slowdown on an independent
workload separately from a speedup elsewhere.

Use an existing end-to-end case when it can expose the failure. Add a
permanent test only for distinct behavior. When consolidating tests, identify
the failure each unique assertion can still detect. Keep exploratory probes,
profiles and transient benchmarks outside the source tree.

Report the comparison, measured result, uncertainty and resulting decision
in the normal review or change summary. Include the minimal reproducer when
useful. An estimate is not a measurement. Never present a planned check as run.
