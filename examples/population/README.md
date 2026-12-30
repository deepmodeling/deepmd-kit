# Atomic population reference data

`train/input_torch.json` describes a DPA3 model with one input parameter per
atom and two electronic population outputs. The Ti–O system in `data` has
50 frames of 288 atoms. The last axis of `set.000/atomic_population.npy`
contains the α and β populations in that order.

The configuration and labels are provided for reference. Population
training and inference are unavailable in this runtime.
