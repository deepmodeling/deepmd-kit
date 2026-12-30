# Developing DeePMD-kit

Start at the user's command, API or model file. Trace the actual call in this
checkout. Establish the observable result and the smallest check that could
disprove the change. Respect the requested scope and preserve unrelated work.

## Decisions

- Preserve physical correctness and the supported public contract first.
  Among correct choices, prefer efficient execution and a single maintainable
  implementation. State any real tradeoff and the evidence behind it.
- Fix the cause in the code that owns the behavior. Remove superseded paths
  and update all callers. Keep a boundary check when it enforces a real
  constraint. Do not keep internal aliases for tests or private scripts.
- Make routine decisions within scope. Escalate a genuine conflict over
  public behavior, scientific meaning or authority. A design or review request
  authorizes analysis. It does not authorize edits, commits or publication.

## Choose guidance by the decision

Follow the relevant link and read its instructions even if the client does
not discover repository skills automatically. Combine guides when the work
has several distinct decisions. A routine local edit needs no ceremony.

| Decision                                                              | Guide                                                              |
| --------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Where does the behavior belong? Which implementation should survive?  | [Design principles](.agents/skills/design-principles/SKILL.md)     |
| What must stay true for this change to be accepted?                   | [Project goals](.agents/skills/project-goals/SKILL.md)             |
| Which explanation or optimization is supported by measurements?       | [Empirical research](.agents/skills/empirical-research/SKILL.md)   |
| How does a descriptor expose the same semantics to NumPy and PyTorch? | [Add a descriptor](.agents/skills/add-descriptor/SKILL.md)         |
| Where does a physical response or parameter gradient disappear?       | [Debug gradient flow](.agents/skills/debug-gradient-flow/SKILL.md) |

For a substantial change, identify the affected goal, select a design and
test its most uncertain assumption. Report the evidence in the work itself
or the review. Keep project standards stable unless a maintainer changes
them. A failing check is not permission to relax a goal.

## Locate the work

Start with a matching input, such as [SE-A water](examples/water/se_e2_a/input.json)
or [DPA4 multi-task training](examples/water/dpa4/input_multitask_preset.json).
Use `dp doc-train-input --out-type json_schema` for the accepted fields and
`dp show model.pt --json` for a checkpoint's recorded tasks. Python test
paths below are relative to `source/tests/`.

| Concern                       | Start in                                                       | First check                                                        |
| ----------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------ |
| Commands, inputs and presets  | `deepmd/main.py`, `deepmd/entrypoints/`, `deepmd/config/`      | Normalize an example in `common/test_examples.py`.                 |
| Graphs, features and outputs  | `deepmd/dpmodel/`                                              | Check a small geometry in `common/dpmodel/` or `universal/`.       |
| Parameters and execution      | `deepmd/model/`, `deepmd/execution/`, `deepmd/kernels/`        | Compare outputs in `consistent/` or gradients in `production/`.    |
| Data, training and metrics    | `deepmd/data/`, `deepmd/train/`, `deepmd/evaluation/`          | Resume one step in `production/test_data_progress_restart.py`.     |
| Predictions and deployment    | `deepmd/infer/`, `deepmd/export/`                              | Reload and predict in `production/infer/` or `production/export/`. |
| Algorithms, operators and SDK | `source/lib/`, `source/op/`, `source/api_c/`, `source/api_cc/` | Load the built library in a client under `source/api_cc/tests/`.   |
| Simulators                    | `source/lmp/`, `source/ipi/`                                   | Run the affected simulator case in its `tests/` directory.         |

Use [CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks. Run tests that
write models from a scratch directory. Use `source/tests/reference/` for
independent inputs, weights and physical predictions. The [user workflows](skills/)
ship with the package.

## Deliver the change

- Keep code, comments and documentation in English. Describe current
  behavior, invariants and units. Leave development history in version control.
  User documentation states how to use the feature and what it returns.
- Extend or consolidate a meaningful test. Avoid checks for incidental
  structure. Never weaken a physical assertion to make a change pass.
- Verify that the intended implementation ran. Inspect skips, compare the
  relevant outputs and review the final diff. Distinguish observed results,
  inferences and remaining gaps. Flag unsupported claims during review.
- When committing is authorized, use the repository's pre-commit checks and
  Conventional Commits for commit messages and PR titles.
