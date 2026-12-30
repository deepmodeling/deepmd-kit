# Train two water tasks with shared weights

Run from `examples/`. [The DPA4C Nano input](input.json) defines the element
order, descriptor and fitting network once in `shared_dict`. Both branches
use these entries. A two-component case embedding identifies the task.
The first task trains on `datasets/water/train/0`, the second on
`datasets/water/train/2`. Each system contains 80 frames.

```sh
dp train training/multitask/input.json -o multitask.out.json
dp show multitask/model.ckpt-4.pt --json
dp test -m multitask/model.ckpt-4.pt --task water_1 -s datasets/water/validation -n 1
dp test -m multitask/model.ckpt-4.pt --task Water2 -s datasets/water/validation -n 1
```

Each of the four updates selects one task with equal probability. In
`multitask.out`, a `nan` in the other task's columns means it supplied
no data for that step.

Check that `tasks` lists `water_1` and `water_2`. The alias `Water2` selects
`water_2`. The two tests should report finite energy and force errors on
the same held-out frame.
