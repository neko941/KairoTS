# Learners

A learner runs local optimization on one client: optimizer, precision and epoch loop.
Strategies call it through `Client.fit`; a strategy's extra objective (a proximal term) comes in as `regularizer`.

**Copy:** `src/kairots/learners/Gradient.py`

```mermaid
flowchart LR
    learners["learners"] --> gradient["Gradient: an optimizer on a loss"]
    learners --> reinforcement["Reinforcement: an optimizer on a reward"]
    learners --> native["Native fit: the model's own fitting"]
    learners --> none["No fitting: nothing to train"]
    reinforcement -.->|acts in| environments["environments"]
```

## Contract

| Member | Purpose |
|---|---|
| `Config` | `epochs`, `learning_rate`, `optimizer`, `precision`, ... |
| `optimizer(*, model) -> Optimizer` | build the optimizer |
| `fit_epoch(*, model, optimizer, batches, device, loss_function, regularizer) -> float` | one pass over prepared batches; mean train loss |

`Stateless` returns no optimizer and has zero gradient epochs.
Parameter-free models such as `Naive` use it.
`FedRidge` also selects it because the strategy computes sufficient statistics directly.
It does not run gradient updates.

`Estimator` fits models with their own training procedure.
Copy `Estimator.py` and select it with `"learner": {"name": "Estimator"}`.
Set `"model": {"name": "XGBoost"}`.
Use `LocalOnly` or `Centralized` only.

## Select it

```json
"learner": {"name": "Gradient", "epochs": 1, "learning_rate": 0.0001}
```

```json
"model": {"name": "Naive"}, "learner": {"name": "Stateless"}
```

## Schedulers

A scheduler in `src/kairots/schedulers/` builds a torch `LRScheduler`.
It lives in the top-level `scheduler` namespace.
It uses `build(*, optimizer, iterations)`.
By default, the worker steps the scheduler once after each client update.
Its state stays in `ClientState.scheduler_state`, private and unbilled like optimizer state.
A Config field `span = "round"` makes it restart after every client update.
It then steps after each optimizer step.
In this mode, `iterations` is the update's epochs times batches.
`Constant` is the default; `Cosine` anneals to `minimum_rate` over `strategy.iterations`.

```json
"scheduler": {"name": "Cosine", "minimum_rate": 0.0}
```


`Denoising` uses the same optimizer contract as Gradient.
It calls the conditional model's `training_loss` instead of sampling during training.
`MultiStep` decays the rate by `factor` at the configured fractions of the total update count.

`Halving` is TSLib's `type1` rule.
After every `interval`-th client update `n`, the rate is `learning_rate * 0.5 ** (n - 1)`.
`Plateau` is torch's ReduceLROnPlateau, stepped on each client update's training loss.
`Exponential` multiplies the rate by `factor` after every client update.
`Gradient.max_gradient_norm` (0 = off) rescales each update's gradient to that 2-norm.
