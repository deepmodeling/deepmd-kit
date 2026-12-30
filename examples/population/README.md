# Atomic electron populations

`train/input_torch.json` describes a DPA3 model with one input parameter per
atom and two electronic population outputs. The Ti–O system in `data` has
50 frames of 288 atoms. The last axis of `set.000/atomic_population.npy`
contains the α and β populations in that order.

Run the following commands in `train`.

```bash
dp train input_torch.json
dp test -m model.ckpt.pt -s ../data
```

Use independent data to evaluate generalization. The bundled system
checks training and prediction on the same labels.
