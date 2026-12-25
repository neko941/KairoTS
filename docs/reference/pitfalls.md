# Pitfalls

Traps this code has hit before, each with what to do instead.
The ids stay fixed; a new pitfall takes the next free id.

## KT2

**When:** printing non-ASCII (tree glyphs, arrows) from the KairoTS Python with -I.

**Trap:** -I ignores PYTHONIOENCODING, so stdout stays cp1252 and print raises UnicodeEncodeError.

**Do:** call sys.stdout.reconfigure(encoding="utf-8") first.

## KT3

**When:** writing comments, docstrings, or docs in KairoTS.

**Trap:** Text that is not about the code goes stale and misleads readers.
This includes tool tags, authorship or approval details, plan or milestone talk, and dated log headings.

**Do:** Keep only what the code is and does, and how it relates to its references (papers, TSLib).
State a known limit as a plain sentence in the component's module docstring.

## KT4

**When:** checking the forecasting parity run.

**Trap:** Test MSE is scaled by default (evaluation.inverse false, BottomUp excepted).
DLinear keeps PyTorch's default init.
The official 1 / input_length start is Average with body-weight patterns.
Older references no longer apply (raw 9.374014854431152, scaled 0.23660719394683838).

**Do:** Compare the scaled reference 0.2682070732116699 (default).
Compare the raw reference 10.65915584564209 with --evaluation.inverse true.
The final round is the last generalization_test_pooled_mse in the output.
Metric keys are <population><generalization|personalization>_<cohort><phase>_....

## KT6

**When:** changing split, scaler or store code and re-running smoke on an existing datasets/ root.

**Trap:** Prepared keys hash files defining the source, partition, store, split, and scaler classes.
They also hash their bases (Parquet.code).
They do not hash imported helper modules (data/calendar.py, data/download.py, numpy helpers).
A change to a helper reuses a stale cache.
Every hashed change leaves the old prepared directory behind.

**Do:** After changing an unhashed helper, delete datasets/<family>/prepared or run scripts/clean.py --prepared.
Run scripts/clean.py --prepared now and then to reclaim disk.

## KT7

**When:** rewriting a reduction in a scaler, loss or metric (for example std as sqrt(nanmean of squares) to skip NaN).

**Trap:** The new formula is mathematically equal but differs in the last float bits.
The scaled parity value drifts, for example to 0.236607164 instead of 0.23660719394683838.
The raw value may still match.

**Do:** Keep the original torch operation on the path without NaN.
Branch only when NaN is present.
Check parity with --data.store.root on a fresh directory.
A cached split hides scaler changes (KT6).

## KT8

**When:** splitting or windowing month-start (or quarterly) dates.

**Trap:** Calendar months differ in length.
A timedelta step set to the smallest gap marks every 31-day month as a gap.
This leaves no complete windows.

**Do:** CompleteWindowRatio._grid counts month starts in months; reuse it for any new continuity check.

## KT9

**When:** monkeypatching a module-level function in a component module (kairots.data.stores.Parquet.code).

**Trap:** registry.get rebinds the class on its category package.
The dotted path kairots.data.stores.Parquet resolves to the class, not the module.
Monkeypatch then fails with "has no attribute".

**Do:** patch sys.modules["kairots.data.stores.Parquet"] (the module object) instead of the dotted string.

## KT10

**When:** editing docs/conf.py, or writing a Python string literal with a backslash escape through a shell heredoc.

**Trap:** scripts/format.py never compiles docs/conf.py.
The heredoc path can put a real newline inside the literal.
The gate then fails with docs=2 (Sphinx ConfigError).

**Do:** edit docs/conf.py with the Edit tool and run `.conda/python.exe -m py_compile docs/conf.py` before the gate.

## KT11

**When:** subclassing a registered component (policy, strategy, model) whose base declares MODELS, TASKS or STRATEGIES.

**Trap:** Registry info reads these class attributes from the component's own file without following inheritance.
A subclass that relies on the inherited value loses the check.
It can otherwise accept unsupported models.

**Do:** restate MODELS, TASKS or STRATEGIES in every registered subclass.

## KT12

**When:** filtering round or summary metrics by phase in a test or script.

**Trap:** Keys read `<population><scoring>_<cohort><phase>_<pooled|mean_client>_<metric>`.
Examples include generalization_test_pooled_mse and unseen_personalization_cohort0_test_....
Thus, startswith("test_") matches nothing.
A leakage comparison then silently includes test scores.

**Do:** match the phase segment (`"test_" in key`) and the `unseen_` prefix, or build the full key.

## KT13

**When:** resetting a client's optimizer state between rounds (FML meme model, any per-round restart).

**Trap:** An empty optimizer_state also drops param_groups.
The next round trains at the initial learning rate.
A run-span schedule is silently undone because the scheduler's state does not rewrite param_groups.

**Do:** keep param_groups and clear only "state"; for a schedule that restarts each round use Cosine `span: "round"`.

## KT14

**When:** building a fresh scheduler on an optimizer restored from a client's saved state (Cosine `span: "round"`).

**Trap:** optimizer.load_state_dict restores the last update's annealed lr.
CosineAnnealingLR's first step keeps the current lr.
Every update after the first then trains at `minimum_rate` (0 by default).
SCAFFOLD option II then divides by that rate.

**Do:** Reset each param group's lr to its `initial_lr` before building a per-update scheduler.
Divide by the summed step sizes, never by the final lr.

## KT15

**When:** adding a registered component (a model, metric, task) under src/kairots.

**Trap:** tests/unit/test_registry.py and tests/unit/metrics/test_metrics.py pin sorted name tuples per category and task.
A new component therefore fails them on the server gate.

**Do:** Add the new name to those tuples in the same change.
A `TASKS` constant decides which per-task tuple it joins.

## KT16

**When:** subclassing a component (a metric, a model) that defines its own `__init__(self, *, config=None)`.

**Trap:** Decorating the subclass with `@dataclass` generates a new `__init__` from the fields.
It shadows the parent's initializer and drops `config`.
The registry's `Metric(config=...)` then raises TypeError at run time.
`Metric()` in unit tests still works.

**Do:** Leave the subclass undecorated.
Only its nested `Config` needs `@dataclass`, subclassing the parent `Config`.
A config listing the component makes `scripts/smoke.py` catch it.

## KT17

**When:** recording dataset family for pretrained or zero-shot runs.

**Trap:** Marking every Composite unknown also hides ETDatasetHour's homogeneous ETTh1/ETTh2 family.
It wrongly enforces cross-dataset calendar checks.

**Do:** Inspect explicit MEMBERS.
Use their common family only when all members agree.
Keep heterogeneous composites and groups unknown.
Retain same-client temporal checks across families.

## KT18

**When:** adding a distribution or sample head to inverse scoring.

**Trap:** A new transformation branch is unreachable unless its HEAD also joins Frozen.evaluate's restore predicate.
Gaussian standard deviation must be scaled without adding the mean.

**Do:** Update the restore predicate and transform together.
Test raw GaussianNLL minus scaled GaussianNLL against the log-scale Jacobian.
Preserve the last sample axis for joint CRPS.

## KT19

**When:** fitting CSDI or TimeGrad.

**Trap:** Gradient calls forward and would train through sampling.
Its forward methods are inference-only and must never receive held-out values.

**Do:** Select Denoising in fp32.
The `training_loss` method owns self-supervised masks or teacher-forced past observations.
Frozen calls forward with prepared inputs only.

## KT20

**When:** adding a choice that a config selects by name (an optimizer, a loss, a scheduler, a regime).

**Trap:** A name table (`optimizers/__init__.py` OPTIMIZERS) cannot carry settings.
Neither can a torch class hard-coded in a strategy or protocol, such as Adapted's Adam or Ditto's SGD.
FML's momentum and weight decay were therefore inexpressible.
This approach also skips the registry and generated docs page.

**Do:** Use one file per component with a nested Config and a build method, as in schedulers/.
The category's `__init__.py` is only the registry surface (docs/reference/conventions.md).
A table is acceptable only for option-free functions whose options already pass through (INITIALIZERS).

## KT21

**When:** a component only works with certain other settings (a learner, an optimizer, a protocol, no groups).

**Trap:** A branch on the component's name in config/schema.py __post_init__ keeps the rule away from the component.
Rules then drift, and every new method needs a central edit.

**Do:** Declare the rule on the component as a literal constant that the schema reads generically.
Use `REQUIRES`, a path to allowed values.
It checks the config and never overwrites a value.
Use a `validate` hook only for a relation between values.
Never add `if self.x.name == "..."` to config/schema.py.

## KT22

**When:** a loss and a metric compute the same quantity (Return, SampleCRPS, GaussianNLL).

**Trap:** Two copies of the computation drift.
Evaluation then runs both (Frozen ran the Battery rollout twice per batch).

**Do:** one class with `ROLES`, or at least one formula function shared by both and computed once per batch.

## KT23

**When:** fitting preprocessing (a scaler) for a regime that releases training data over rounds (Continual).

**Trap:** Fitting on the whole first task uses examples released in later rounds.
The future-task leakage test still passes.
Poisoned round-1 examples moved client scaler means from 0.12 to 499.57.

**Do:** Fit only on what the first round releases (`released(current_iteration=0, ...)`, in the worker's sorted order).
A leakage test poisons future-round data, not only future-task data.

## KT24

**When:** a model chooses between paths (forecast vs reconstruction head, extended vs kept time axis).

**Trap:** Inferring the task from shapes can silently drop a layer from a valid 96 to 96 forecast.
TimesNet treated input_length == output_length as reconstruction.

**Do:** select by the head or task name, never by comparing lengths; add an equal-length test against the reference.

## KT25

**When:** the orchestrator or a store reads a setting that a client group can override (split holdouts, scaler, source).

**Trap:** Reading only the root `experiment.data` ignores `groups[g].data`.
A group's held-out clients then trained, and `unseen_clients` was empty.

**Do:** Resolve per group with `experiment.member(group=g)` and map partition ids to run ids.
Every such feature gets a test with groups.

## KT26

**When:** applying several config changes (CLI overrides, group merges).

**Trap:** Validating after each partial step rejects a valid final config.
Switching to FedBABU failed before finetune_epochs was applied.

**Do:** apply every change, then validate once; keep type parsing and unknown-key errors per change.

## KT27

**When:** citing where a method, dataset, protocol or default comes from, in code, docs or notes.

**Trap:** Citing a port, another library that reimplemented the method, hides what the original does.
A deviation from the port is not a deviation from the method.

**Do:** Cite the paper (authors, venue, year).
When one exists, cite the original repository as `owner/repo` at a pinned commit.
Record a deviation against that original in the component's module docstring.

## KT28

**When:** a config selects components inside another component, such as an optimizer, replay buffer or online regime.

**Trap:** Checking only top-level namespaces silently ignores nested `TASKS`, `REQUIRES`, and `validate` contracts.

**Do:** Walk nested component selections through the same validation path.
Test nested restrictions and keep existing config resolutions unchanged.

## KT29

**When:** a reference comparison depends on optional checkout files, dependencies or raw data.

**Trap:** a skipped comparison can make a green test run appear to establish reference parity.

**Do:** Set `KAIROTS_REQUIRE_REFERENCES=1` in the verification gate.
Fail required reference skips and retain the complete skip summary.

## KT30

**When:** writing a loop that trains a model outside `Gradient.fit_epoch` (a strategy's own objective, online updates).

**Trap:** Calling `loss_function` directly drops the model's `supervision` and `additional_loss`, and the second target of a mixing augmentation.
The run finishes and reports plausible numbers.

**Do:** Build the loss with `kairots.learners.base.training_loss`.
