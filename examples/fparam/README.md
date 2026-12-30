# Frame and atomic parameters

`train/input.json` assigns one electronic temperature to each frame.
`train/input_aparam.json` supplies the same value separately for each atom.

## Frame parameters

From this directory, train and freeze the model for the LAMMPS example.

```sh
cd train
dp train input.json
dp freeze -c model.ckpt.pt -o ../lmp/frozen_model.pt2
```

The `fparam` argument in `lmp/in.lammps` supplies the temperature to the
frozen model. Set the atomic mass to match the simulated system before
running dynamics.

## Atomic parameters

The stored `aparam.npy` files each have a single row of 5,400 values. The
data reader expects one row per frame, with 54 atoms in each of 100 frames.
From `examples/fparam`, prepare a separate training directory. The reshape
preserves frame and atom order.

```sh
python - <<'PY'
from pathlib import Path
import shutil

import numpy as np

work = Path("atomic")
work.mkdir()
shutil.copytree("data", work / "data")
(work / "train").mkdir()
shutil.copy("train/input_aparam.json", work / "train")
for path in (work / "data").glob("*/set.*/aparam.npy"):
    nframes, width = np.load(path.with_name("coord.npy")).shape
    values = np.load(path).reshape(nframes, width // 3)
    np.save(path, values)
PY
cd atomic/train
dp train input_aparam.json
```
