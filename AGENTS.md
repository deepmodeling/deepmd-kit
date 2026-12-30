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

| Concern                                              | Start in                                                                                     |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| User commands, inputs and presets                    | `deepmd/entrypoints/`, `deepmd/config/`                                                      |
| Model mathematics, graph inputs and physical outputs | `deepmd/dpmodel/`                                                                            |
| Parameters, execution and device implementations     | `deepmd/pt_expt/model/`, `deepmd/pt_expt/execution/`, `deepmd/pt_expt/kernels/`              |
| Sampling, objectives, restart and metrics            | `deepmd/data/`, `deepmd/dpmodel/train/`, `deepmd/pt_expt/train/`, `deepmd/evaluation/`       |
| Public predictions and frozen programs               | `deepmd/infer/`, `deepmd/pt_expt/infer/`, `deepmd/pt_expt/export/`                           |
| Native algorithms, operators, SDK and simulators     | `source/lib/`, `source/op/`, `source/api_c/`, `source/api_cc/`, `source/lmp/`, `source/ipi/` |

Use `CONTRIBUTING.md` for setup, checks and contribution conventions.
`skills/` contains the user workflows distributed with DeePMD-kit.
Use the nearest behavior test under `source/tests/` or beside the native
consumer. Run tests that write models in a scratch directory.
For transferred scientific tasks, `source/tests/reference/` records
independent inputs, parameters, predictions and derivative conventions.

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
