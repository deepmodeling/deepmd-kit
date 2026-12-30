# Fit the electronic density of states (DOS)

DeepDOS predicts the electronic density of states on a fixed energy grid. See the [DeepDOS paper](https://doi.org/10.1103/PhysRevB.105.174109) and the [silicon example](../../examples/dos/train/input.json).

## Fitting network and data

Set `model.fitting_net.type` to `"dos"` and `numb_dos` to the number of energy bins (for example, `NEDOS` in VASP). Use the same grid for all frames and align the energy reference, for example by shifting each spectrum by its Fermi level.

```json
{
  "fitting_net": {
    "type": "dos",
    "numb_dos": 250,
    "neuron": [
      120,
      120,
      120
    ],
    "resnet_dt": true,
    "seed": 1
  }
}
```

In each `set.*` directory, store the total DOS in `dos.npy` with `numb_dos` values per frame and the site-projected DOS in `atom_dos.npy` with `numb_dos` values per atom in frame order.

## Loss

Use `dos` and `ados` for the global and atomic spectra. The `cdf` and `acdf` terms compare their cumulative distributions, defined for a density of states $g$ by

$$D(\epsilon) = \int_{e_{min}}^{\epsilon} g(\epsilon')d\epsilon'$$

The `start_pref_*` and `limit_pref_*` options specify the initial and limiting weights of each term. Set both to zero to omit a term. This example fits only the site-projected DOS.

```json
{
  "loss": {
    "type": "dos",
    "start_pref_dos": 0.0,
    "limit_pref_dos": 0.0,
    "start_pref_cdf": 0.0,
    "limit_pref_cdf": 0.0,
    "start_pref_ados": 1.0,
    "limit_pref_ados": 1.0,
    "start_pref_acdf": 0.0,
    "limit_pref_acdf": 0.0
  }
}
```

## Train and test the model

Run the silicon example from the source directory.

```bash
cd examples/dos/train
dp train input.json
dp test -m model.ckpt.pt -s ../data/heat-221 -d results -a -n 1
```

`dp test` requires the total DOS. The `-a` option additionally compares the atomic DOS and requires both labels. For the first frame, `results.dos.out.0` has `numb_dos` rows and `results.ados.out.0` has `natoms * numb_dos` rows. The columns contain the reference and predicted values, respectively.
