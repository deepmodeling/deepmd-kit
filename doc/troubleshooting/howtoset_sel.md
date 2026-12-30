# How to choose the neighbor count

For a descriptor with a fixed-size neighbor list, measure neighbor counts
at the model cutoff on representative configurations. Include dense
configurations expected during simulation. Too few slots truncate the
environment, while unused slots cost memory and computation.

Use [Determine `sel`](../model/sel.md) to choose per-species or mixed-type
counts. For a model that retains all neighbors within the cutoff, consult
its descriptor guide before changing `sel`.
