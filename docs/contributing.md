# Contributing

## What gets added

- Methods (models, strategies, metrics, ...) implement a published, peer-reviewed paper or a standard baseline.
  Cite the paper in the class docstring.
- Add a component by adding its file; see [Customization](customization/index.md).
  Copy the reference file named on its page.
- A reproduction config goes under `configs/reproduce/<paper>/Table<N>[-<Model>][-<Dataset>].json` (`Fig<N>` for a figure).
  Use one file per dataset.
  Models that share every setting are swept in one file.
  A `reproduces` block names the paper and code.
  The file name identifies the table.
  `sweep` contains only what changes, such as horizon or fold.
  Every other runnable config goes under `configs/examples/<task>/`.
  Add one only for a combination that has run end to end.

## Faithful methods

Each method reproduces its original paper exactly, with nothing added and nothing left out.
Where the paper is silent, the official code decides.
Unavoidable deviations are listed in [design notes](explanation/notes.md).
A new idea is its own component and never changes a reproduced method.

A config that reproduces a published setting declares it.
The docs list it under [Paper settings covered](reference/reproductions.md):

```json
"reproduces": {
  "paper": "arXiv:2205.13504v3",
  "code": "https://github.com/cure-lab/LTSF-Linear/tree/<commit>"
}
```

Every value elsewhere in that config comes from the paper, or from the official code where the paper is silent.
A config covers only its paper's own method.
Leave out a baseline column when another paper config already runs it with the same settings.
A config without the block is an example of a framework feature and makes no paper claim.

## Rules

- Follow the [conventions](reference/conventions.md).
  Use the specified file and class names, glossary, keyword-only parameters, and complete type hints.
  `scripts/check_style.py` checks them.
- Registry directories hold one public class per file, and underscore-prefixed files are private helpers.
  Structural source kinds belong in `data/kinds/`; `data/sources/` contains datasets and their selectable combinators.
- Raw data under `datasets/<Family>/raw/` is read-only.
  Run outputs go to `runs/`; neither is tracked.
- Record each design decision in [design notes](explanation/notes.md) when you make it.
  Put the newest decision first.
  Omit dated headings and process chatter.
- Update the docs page of a component kind when its contract changes.
- Read [pitfalls](reference/pitfalls.md) before adding a component; add one when a trap is found.

## Where tests go

`tests/unit` and `tests/integration` mirror `src/kairots`.
A component's tests live in `tests/<unit|integration>/<category>/test_<Component>.py`.
Examples: `tests/unit/models/test_PatchTST.py`, `tests/unit/data/sources/test_M4.py`.
Tests spanning a family go in the family's file (`tests/unit/strategies/test_Submodel.py`).
Tests spanning a whole category go in a lowercase file there (`tests/unit/metrics/test_metrics.py`).
Cross-cutting tests (config, registry, runtime, style) stay directly in `tests/unit` or `tests/integration`.
Every new directory needs an `__init__.py`, so files with the same name in `unit` and `integration` do not clash.
`tests/fixtures/paths.py` gives `ROOT` and `TESTS` for tests at any depth.

## Before you finish

Run the gate from the repository root; CI (`.github/workflows/tests.yml`) runs the same steps.

```bash
python scripts/format.py        # ruff fix + format, then the style checks (--check: report only)
python -m pyright               # src, tests, scripts
python -m pytest -q
python scripts/docs.py          # Sphinx; warnings are errors
python scripts/smoke.py         # every config for one iteration (downloads data)
python scripts/leakage.py       # training is identical with a poisoned test set
```

`git config core.hooksPath .githooks` makes every push run the style and type steps first (`.githooks/pre-push`).

Smoke includes pretrained examples.
It runs their source configurations first and reuses each source once.
It passes the resulting temporary checkpoint to the target.
Checkpoints and runs are removed when smoke finishes.
A missing source, failed source run or missing checkpoint fails the dependent example.
Models that draw samples (`model.samples`) draw one sample in smoke.
Smoke checks the sampling path, not the configured sample count.

`python scripts/clean.py` deletes regenerable caches; it never touches `runs/`, `datasets/` or `.conda/`.
`--prepared` also deletes the prepared datasets.
Their keys include the data-path code, so each code change leaves old datasets unused.

## Versions

A version is `X.Y.Z`, and the bump follows what it means for existing results.

| Bump | When | Existing runs |
|---|---|---|
| `X` | a change that alters results of existing configs, including a fix that does | rerun |
| `Y` | an added feature: a component, source, config or option | still valid |
| `Z` | a bug fix that leaves results unchanged | still valid |

Each version is a git tag `vX.Y.Z`, the `version` in `pyproject.toml` and `kairots.__version__`.
