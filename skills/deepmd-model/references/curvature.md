# Predict and fit energy curvature

For `N` atoms let `d = 3N`. Flatten the Cartesian coordinates `x` in
atom order with x, y, z consecutive per atom. The energy Hessian
`H[a,b] = ∂²E / (∂x[a] ∂x[b]) = −∂F[a] / ∂x[b]` is a `d × d` matrix
in eV/Å² at fixed cell and fixed model conditions.

- To **predict** a matrix, load a differentiable energy checkpoint
  (`.pt`) with `infer.open_session`. Request `outputs=("hessian",)`.
  This requires support for second derivatives. The checkpoint needs
  no curvature labels or special training. A frozen program can only
  evaluate its declared outputs.
- To **fit** matrices, provide the full Hessian for every frame of
  the supervised task, including validation. Choose the full loss
  for small systems or a Hessian-vector product (HVP) loss to avoid
  forming the full predicted matrix. Both choices need the full
  reference matrices. An HVP setting belongs to the training loss.

## Prepare the labels

Use both axes in exactly the coordinate order. A packed triangle,
a mass-weighted dynamical matrix and a force Jacobian all require
conversion. In particular, negate a force Jacobian. When permuting
atoms, permute both matrix axes in groups of three. Check symmetry
and, for a translation-invariant potential, that uniform translations
give zero response to numerical accuracy.

| Data source | Matrix per frame                                                                           | Supported objectives                          |
| ----------- | ------------------------------------------------------------------------------------------ | --------------------------------------------- |
| NumPy       | `set.*/hessian.npy` of shape `(frames, d*d)` in C row-major order                          | Full matrix                                   |
| LMDB        | Flattened field `hessian` of length `d*d` in each record, using the frame's own atom order | Full matrix, exact HVP, finite-difference HVP |

For mixed NumPy systems with padded slots, store the full slot width on
both axes, zeroing padded rows and columns. In LMDB prefer compact real
atoms with the corresponding full matrix. Padding does not count in
the loss. Keep frames without Hessians in a separate training task with
the curvature term disabled. Do not replace an unavailable matrix with
zeros.

```sh
dp skills read deepmd-data references/lmdb.md
dp skills read deepmd-train
```

## Set the objective

In `loss` use `"type": "ener"` (also accepted as `ener_hess`) and set
`start_pref_h` or `limit_pref_h` to a positive value. Both default to
zero, which disables curvature even if `hvp` is present. Set both
endpoints equal to keep the weight fixed.

| `loss.hvp`                                                           | Predicted quantity                                                    | Conditions                                                                                                                 |
| -------------------------------------------------------------------- | --------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Omitted                                                              | Full matrix                                                           | Differentiable energy. Use `loss_func` of `mse` or `mae`. Huber loss is unsupported here.                                  |
| `{}` or `{"method":"exact","num_probes":1}`                          | Exact energy derivatives applied to one sampled direction             | Use a nonmagnetic energy model, no `atom_exclude_types`, LMDB for every split and only frame virials. Omit `displacement`. |
| `{"method":"finite_difference","num_probes":2,"displacement":0.001}` | Two projected responses estimated from centered differences of forces | Same HVP requirements, plus deterministic forces and a positive finite displacement in Å.                                  |

For either HVP method `num_probes` is a positive integer. Every probe
`z` is a vector of `d` independent signs ±1. Training draws fresh
probes on each visit. Validation reuses the same probes for a given
frame. For `K` probes and reference matrix `H_ref` the projected
squared error per frame is

```text
sum_k ||H z_k − H_ref z_k||² / (K d²)
```

The exact estimator has the same expectation as the mean squared
error over all `d²` matrix entries. More probes reduce sampling noise
at additional cost. The projected term always uses squared errors
even when the other terms use MAE or Huber. Training averages these
normalized errors over frames. The `rmse_hvp` diagnostic takes the
square root of that average.

For finite differences each coordinate moves by `±displacement`.
The estimate is `[F(x − step z) − F(x + step z)] / (2 step)`. Energy,
force and virial targets still refer to `x`.

Choose a step large enough to resolve the motion. DeePMD rejects a step
if either displaced coordinate is nonfinite or a nonzero shift rounds
back to the original coordinate at input precision. For a neighbor
pair active on both sides, DeePMD also rejects a step if the atoms
move relative to each other but the same image gives identical
displacement vectors at the precision used by the model. A uniform
translation is a valid probe even when both forces agree.

For element-specific experts, you can keep `moe.mat_prob` nonzero.
The center and both sides of every probe share the same MAT draws.
For Uni-Mol disable `dropout`,
`emb_dropout`, `attention_dropout` and `activation_dropout` so the
two displaced evaluations use the same energy function.

## Run both fits on a small analytic example

Start in a fresh directory. The example reuses only the training
settings and DPA4C Nano model from the water input. It creates
isolated H₂ configurations along x. The synthetic pair has equilibrium
distance 0.74 Å and spring constant 1 eV/Å². At separation `r` its
energy in eV is `0.5 × (r − 0.74)²` with `r` in Å. The diagonal
three-by-three blocks of the Hessian have one longitudinal and two
transverse curvatures. The off-diagonal blocks carry their negatives.

```sh
dp skills example water &&
cd water &&
python - <<'PY' &&
import json
from pathlib import Path

import lmdb
import msgpack
import numpy as np

for name, distances in [("fit.lmdb", [0.72, 0.80]), ("check.lmdb", [0.76])]:
    Path(name).mkdir()
    meta = {"type_map": ["H"], "nframes": len(distances),
            "frame_nlocs": [2] * len(distances)}
    with lmdb.open(name) as db, db.begin(write=True) as txn:
        txn.put(b"__metadata__", msgpack.packb(meta))
        for i, r in enumerate(distances):
            dr = r - 0.74
            block = np.diag([1., dr / r, dr / r])
            arrays = {
                "atom_types": np.array([0, 0]),
                "coords": np.array([[0., 0., 0.], [r, 0., 0.]]),
                "forces": np.array([[dr, 0., 0.], [-dr, 0., 0.]]),
                "hessian": np.block([[block, -block], [-block, block]]).ravel(),
            }
            record = {k: {"type": v.dtype.str, "shape": v.shape, "data": v.tobytes()}
                      for k, v in arrays.items()}
            record["energies"] = 0.5 * dr**2
            txn.put(f"{i:012d}".encode(), msgpack.packb(record, use_bin_type=True))

cfg = json.loads(Path("quickstart/dpa4c.json").read_text())
cfg["model"]["type_map"] = ["H"]
cfg["model"]["descriptor"]["precision"] = "float64"
cfg["model"]["fitting_net"]["precision"] = "float64"
cfg["training"]["training_data"]["systems"] = "fit.lmdb"
cfg["training"]["validation_data"] = {"systems": "check.lmdb", "batch_size": 1}
cfg["loss"].update(start_pref_h=1, limit_pref_h=1)
Path("full.json").write_text(json.dumps(cfg, indent=2))
cfg["loss"]["hvp"] = {"method": "exact", "num_probes": 2}
cfg["training"].update(save_ckpt="projected/model.ckpt", disp_file="projected.out")
Path("projected.json").write_text(json.dumps(cfg, indent=2))
PY
dp train full.json &&
dp train projected.json -o projected.out.json
```

Look for `rmse_h_trn` and `rmse_h_val` in `lcurve.out`. The second
run writes `rmse_hvp_trn` and `rmse_hvp_val` in `projected.out`.
Both runs should report finite errors at steps 1 and 2. The projected
loss samples directions, so the training curves need not coincide.
Compare both models against the same full reference Hessian below.

To try centered force differences on the same training examples,
keep the number of probes and give the run separate outputs.

```sh
python - <<'PY' &&
import json
from pathlib import Path

cfg = json.loads(Path("projected.json").read_text())
cfg["loss"]["hvp"].update(method="finite_difference", displacement=0.001)
cfg["training"].update(save_ckpt="fd/model.ckpt", disp_file="fd.out")
Path("fd.json").write_text(json.dumps(cfg, indent=2))
PY
dp train fd.json -o fd.out.json
```

## Evaluate a labeled frame and check a directional derivative

```sh
dp test -m model.ckpt-2.pt -s check.lmdb -d result
dp test -m projected/model.ckpt-2.pt -s check.lmdb -d projected/check
```

With a supported checkpoint and a labeled frame, `dp test` evaluates
the **full** matrix even after HVP training. Each of `result.h.out`
and `projected/check.h.out` has 36 data rows for this two-atom frame.
Columns give reference and predicted entries in row-major order.
The test pools entries for all real atoms on both axes. Full-matrix
training also removes atoms in `atom_exclude_types` from both axes
and weights each contributing frame equally. Start with a small system
because the matrix size grows quadratically with the atom count.

Check the predicted matrix against the force response of the *same*
model and geometry. The example uses isolated atoms. Supply actual
cell vectors and electronic conditions for systems that require them.

```sh
python - <<'PY'
import numpy as np
from deepmd import infer
from deepmd.atomistic.frames import AtomicFrames

x = np.array([[[0., 0., 0.], [0.76, 0., 0.]]])
z = np.array([[[1., 1., 1.], [-1., 1., -1.]]])
with infer.open_session("model.ckpt-2.pt") as session:
    assert session.type_map == ("H",)
    h = session.predict(AtomicFrames(x, [0, 0]), outputs=("hessian",))["hessian"]
    assert h.shape == (1, 6, 6) and np.isfinite(h).all()
    print("Asymmetry", np.abs(h[0] - h[0].T).max())
    hz = h[0] @ z.ravel()
    for step in (1e-3, 1e-4, 1e-5):
        minus = AtomicFrames(x - step * z, [0, 0])
        plus = AtomicFrames(x + step * z, [0, 0])
        fm = session.predict(minus, outputs=("force",))["force"]
        fp = session.predict(plus, outputs=("force",))["force"]
        estimate = (fm - fp).ravel() / (2 * step)
        print(step, np.abs(hz - estimate).max())
PY
```

Each matrix has shape `(3*N, 3*N)` in real atom order. Expect small asymmetry. The remaining lines
show displacement in Å and maximum error in eV/Å². On a smooth
configuration expect the error to fall approximately quadratically
as the step decreases, until cancellation or finite precision dominates.
If it does not, check the force sign, tensor order, precision and
whether a displacement changed neighbor selection. This checks
derivative consistency independently of the fit to the labels.
