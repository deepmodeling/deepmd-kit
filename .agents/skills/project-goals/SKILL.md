---
name: project-goals
description: Identify the scientific results, data integrity and compatibility that DeePMD-kit users rely on.
---

# Project goals

## Data and evaluation

Each sample retains its source, frame, atom order, element mapping, cell,
units, conditions and labels through conversion, batching and evaluation.
Identical coordinates can describe distinct spin or electronic states.
Missing labels, measured zeros and padding have distinct meanings. A
change in batch boundaries preserves the selected samples and the totals
and valid counts used for each reported metric.

Invalid input fails before it can silently change a prediction or damage
a source. Publishing a dataset or model preserves the last usable version
until its replacement is complete and readable by the intended consumer.

## Predictions and derivatives

For the same model, inputs and requested outputs, supported execution
paths agree within the accuracy of their precision and physical
approximations. Energies, forces, virials and tensor outputs obey the
model's symmetry, periodicity and derivative conventions. Unused storage
does not affect predictions. Vacant neighbor slots follow the model's
[saved neighborhood convention](../../../doc/troubleshooting/model-compatibility.md#reproduce-an-earlier-prediction).
Training through a derivative requires correct gradients with respect
to the trainable parameters.

PyTorch `.pt` checkpoints preserve the model definition and weights.
For supported models, checkpoints from earlier runs work directly for
prediction and fine-tuning. The same task, physical inputs, atom mapping
and neighbor selection reproduce the original predictions.
Frozen models preserve the predictions promised by their export settings.
Portable `.dp` models support reference evaluation with NumPy without
importing PyTorch. The [native engine interfaces](../../../doc/development/cmake.md#add-a-cuda-training-engine)
let extensions register a program, accept supported requests and leave
other batches to the general implementation.

## Training and continuation

A shared parameter has one identity and one optimizer state. Tasks retain
their own conditions and any statistics that depend on their neighborhoods.
Each update uses every participating rank's contribution. A parameter
absent from the loss remains distinct from one whose gradient is zero.
A skipped update consumes its batch without advancing the learning rate
or the moving average of the weights.

A full checkpoint from the same version restores sampling, random state,
model buffers, optimizer, schedule and any active scaling or averaging
state. With unchanged data, settings and process count, restart resumes at
the next unconsumed batch, including with prefetching. Under deterministic
execution, the next update matches uninterrupted training. Otherwise,
differences must stay within the measured variation of equivalent runs.

Initialization loads compatible weights. [Fine-tuning](../../../doc/train/finetuning.md)
transfers selected parameters to a target task. Both start with a fresh
optimizer, schedule and sampling sequence. Reordering elements preserves
the association between each retained species and its learned parameters.

## Simulation

A client receives outputs in its own atom order and units. Partitioning
returns ghost contributions to their owners and counts each contribution
to global observables once. Rebuilding neighbors, reusing a plan or
replacing a buffer preserves the physical result. Ranks follow a compatible
communication sequence through retries and recoverable failures. The
runtime respects the caller's buffer lifetimes and stream ordering.
