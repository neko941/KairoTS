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
What the paper does not mention is a gray area, and only a gray area may come from the official code.
Without official code, a gray area is recorded as unresolved in the method's evidence and decided by the maintainer, never filled by a guess.
When neither the paper nor the official code handles a case, raise a clear error that identifies the gap.
Leave new fallback behavior to the method's authors.
A method runs only where its paper's mechanisms apply unchanged.
A mechanism defined for classes (a pseudo label, a class mask) is not reinterpreted for forecasting; the method refuses that task instead.
Unavoidable deviations are listed in the component's module docstring.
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

### Paper header

A component from a paper starts its module docstring with a one-line description, a blank line and these fields, in this order:

```text
Gradient-based sub-model extraction: the server keeps each client's neurons with the largest gradients.

Title: FedGSE: Gradient-Based Submodel Extraction for Resource-Constrained Federated Learning
Authors: Chen et al.
Venue: IEEE Transactions on Mobile Computing, 2026
DOI: 10.1109/TMC.2025.3647623
Preprint: openreview:ZltAP7Q4g4
Code: none
ID: 186403
Family: PartialTraining > Masked
Tasks: Classification
```

- Title: the paper's exact title.
- Authors: up to two surnames, then "et al.".
- Venue: the full venue name and year, or "preprint".
- DOI and Preprint: the DOI, and the arXiv or OpenReview id with its version; `none` when missing.
- Code: the authors' official repository pinned to a commit (`/tree/<commit>`), one `Code:` line per repository; `none` without one.
  A third-party reimplementation never goes here.
- Family: the component's branch, such as `PartialTraining > Sliced`.
  A component that combines families lists each branch, separated by commas, such as `Model > Convolutional > Over images, Model > Transformer > Feature tokens`.
  Its `GROUP` is then a tuple of the same names, such as `("Convolutional > Over images", "Transformer > Feature tokens")`.
  A metric's `GROUP` holds the whole branch, such as `"Point forecast > Scaled"`.
- Tasks: only the tasks the paper covers.

Tag each mechanism with the paper's section or equation, an `official code:` file and line, or a dated maintainer decision labeled `gray area`.
The body never repeats a header field, such as the authors, venue or arXiv id.
`kairots check docs` checks the fields and their order.

### Extra fields

Optional fields follow the paper header, in this order, and only when known.
A component without a paper header puts them right after its description and blank line.
`scripts/catalogue.py` reads them for the catalogue page, and each component page lists them.

```text
Published: https://proceedings.mlr.press/v235/toner24a.html
OpenReview: https://openreview.net/forum?id=xl82CcbYaT
Slides: https://example.org/slides.pdf
Time complexity: L log L
Memory complexity: L log L
Test steps: 1
Pretraining data: Electricity, M4 (paper, Table 7)
Granularity: 1 hour
Variates: 11
Clients: 12 stations
Samples: 35,064 per station
CV: 0.93±0.03 (SoftwareX 2026)
Span: 2013-03 → 2017-02
Download: Auto
Data note: Missing values (NA) stay NaN; wind direction is dropped.
Error type: Scaled
Symmetry: Symmetric; over- and under-forecasts count the same.
Optimal for: Median
Caveat: Below 1 beats the in-sample naive benchmark.
Error source: https://arxiv.org/abs/2203.10716 Eqs. 46-47
```

- Published: the published version's page when it has no DOI; a DOI goes in the `DOI` field instead.
- OpenReview: the OpenReview forum when `Preprint` is an arXiv id.
- Slides: the authors' slides.
- Time complexity, Memory complexity and Test steps: the model's training time, training memory and inference steps in the input length `L`.
  KairoTS is their home record; values come from the paper or official code only, never estimated, and stay blank when unknown.
- Pretraining data: the public datasets a foundation model was trained on, by their KairoTS names where they have one.
  The model page warns about each of them.
- Granularity, Variates, Clients, Samples, CV and Span: a data source's raw statistics; CV is the coefficient of variation, mean±std over clients.
  A value copied from the dataset table of the SoftwareX 2026 paper in the README's Citation section ends with ` (SoftwareX 2026)`.
- Licence: the data's licence as its original host states it.
- Download: `Auto` when the loader downloads the raw files, `Manual` when they must be fetched by hand.
- Data note: one line on what the loader keeps or changes.
- Error type, Symmetry, Optimal for, Caveat and Error source: what Hewamalage, Ackermann and Bergmeir (arXiv 2203.10716) say about a metric.
  Error type is the paper's group (Scale-dependent, Percentage, Scaled).
  Optimal for is the statistic the measure rewards (Mean or Median), and Caveat is the paper's main warning.
  Error source is the paper's link and equation numbers, and a metric the paper does not cover leaves all five out.

### Checking a port when the paper is not on time series

A paper evaluated on images or text has no numbers to compare against, so check the port in five steps.

1. List every mechanism the paper describes and every one the official code's default configuration turns on.
   Then sort each into one of three cases.
   - The paper describes it: port it, even if the paper mentions it only in passing.
     For example, HeteroFL's static batch normalization and Masked Cross-Entropy Loss.
   - The paper is silent and the code has it: port it.
     For example, FedRolex's label mask, which is on in its `config.yml`.
   - Neither has it: leave it out, even if it would help on time series.
     For example, Federated Dropout has no label mask, because neither its paper nor its code has one.
   - Neither settles a choice the method cannot run without: record it as unresolved and ask the maintainer.
     For example, which sub-model labels FedGSE's similar data before a client has trained once (FedGSE has no public code).

   Read the whole paper, experiments included, before deciding it lacks a mechanism.
   Note which of the first two cases each mechanism comes from, in the module docstring.
2. Reduce the method to its baseline: a run where it must equal the baseline, such as every model rate at 1 against FedAvg.
   The curves must match, or the gap must come from a difference you can name.
   For example, FedAvg keeps each client's optimizer state, while sub-model methods start a fresh optimizer every round.
3. Run the paper's own comparison on time-series data under the paper's protocol: the same baselines and the same budget.
   For example, give Federated Dropout the same capacity levels as the method.
   Compare rankings and each method's relative difference to the baseline, not absolute values.
4. If the ranking differs from the paper's, switch off one mechanism that depends on the domain at a time on one small dataset.
   Examples are a Scaler or the normalization layer.
   Compare the runs at equal rounds, not only the final one.
5. Report what the ablation shows in the pull request.
   The method keeps the paper's defaults.
   A change that only helps on time series becomes its own component, never a change to the method.

## Rules

- Follow the [conventions](reference/conventions.md).
  Use the specified file and class names, glossary, keyword-only parameters, and complete type hints.
  `scripts/check_style.py` checks them.
- Registry directories hold one public class per file, and underscore-prefixed files are private helpers.
  Structural source kinds belong in `data/kinds/`; `data/sources/` contains datasets and their selectable combinators.
- Raw data under `datasets/<Family>/raw/` is read-only.
  Run outputs go to `runs/`; neither is tracked.
- State each design decision that affects results in the component's module docstring, without dates or process chatter.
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
python scripts/format.py --check # Ruff, AI-SLOP Detector, Semgrep, dependency audit and repository style
python -m pyright               # src, tests, scripts
python -m pytest -q
python scripts/docs.py          # Sphinx; warnings are errors
python scripts/smoke.py         # every config for one iteration (downloads data)
python scripts/leakage.py       # training is identical with a poisoned test set
python scripts/fingerprint.py write after.json   # every model's seeded weights, outputs and gradients; compare with a record of the old commit
```

Install the `dev` extra and the `tools` dependency group (`pip install -e ".[dev]" --group tools`, pip 25.1 or later) to get the scanners.
`requirements-check` is in a dependency group because it installs from git, which a PyPI release cannot depend on.
They report findings under `src/` for review.
Semgrep fetches the public Python rules and runs with metrics disabled.
`requirements-check` reports available updates for the core and `dev` dependencies in `pyproject.toml`.
It checks exact version pins against OSV.
Unpinned declarations have update information only.
Use `python scripts/format.py` for Ruff autofix and formatting.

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

Each version is a git tag `vX.Y.Z` and the `version` in `pyproject.toml`.
`kairots.__version__` reads the installed version, so `pyproject.toml` is the one place to change it.

## Releases

`.github/workflows/release.yml` builds the wheel and source archive when a GitHub release is published and uploads them to PyPI.
It does nothing until the repository variable `PYPI_PUBLISH` is `true`.
To turn it on, add this repository as a trusted publisher on PyPI, with workflow `release.yml` and environment `pypi`.
Then create the `pypi` environment in the repository settings and set the variable.
No token is stored: PyPI checks the workflow's identity instead.

## Complexity values

The three complexity fields are KairoTS's own record, kept in the model's module docstring.
A value is added or changed only with a source: the maintainer, or a paper section or table cited in the docstring body.
A model without a known value leaves the fields out, which shows as blank on its page.
Values use `L` for the input length and one letter for each other size, `log`, powers and products, such as `1`, `L`, `L log L` and `k^2 L`.
Nothing reads or syncs an outside table for these values.

## What fills a component page

| Docstring field or constant | Page section |
|---|---|
| Summary line | Title |
| Paper header and Extra fields | Facts |
| `GROUP`, `TASKS`, `MODELS`, `SOURCES`, `NEEDS` | Facts and Works with |
| Nested `Config` fields and limits | Settings |
| A config under `configs/` that selects it | Usage and Example config |
| Docstring body | How it works |
| A body part that starts with a line "Differences ...:" | Differences from the paper |
| `EXTRA`, the optional install group a component needs | Install line in Facts |
| `REQUIRES` | Needs line in Facts |
| Tests naming it | Checked by |
