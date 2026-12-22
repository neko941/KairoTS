# Augmentations

An input augmentation changes `batch_x` only and never changes targets, validation data or test data.
Mixup, EMixup and CutMix also pair targets and weight both losses with their sampled mixing ratio.
The worker uses the job's seeded generator, so Serial and Ray draw identical transforms.
Augmentation is off unless `data.augmentation` is set.

**Copy:** `src/kairots/augmentations/Jitter.py`

```mermaid
flowchart LR
    augmentations["augmentations"] --> values["Values: change the amplitude"]
    augmentations --> time["Time axis: change the timing"]
    augmentations --> mixing["Mixing: blend two samples and their targets"]
    augmentations --> combined["Combined: several families at once"]
```

| Family | Augmentations |
|---|---|
| Values | `Jitter`, `Scaling`, `Rotation`, `Vflip`, `MagnitudeWarp`, `AmplitudeCensorSpike` |
| Time axis | `Hflip`, `Permutation`, `TimeWarp`, `WindowSlice`, `WindowWarp` |
| Mixing | `Mixup`, `EMixup`, `CutMix` |
| Combined | `RandomPerturbations` |

## Contract

| Member | Purpose |
|---|---|
| `Config` | nested dataclass, `name` first |
| `apply(*, batch_x, generator) -> Tensor` | input-only transform with the same shape |
| `apply_batch(*, batch_x, batch_y, generator)` | sample mixing with target-weighted loss |

## Select it

```json
"data": {"augmentation": {"name": "Jitter", "sigma": 0.03}}
```

Mixup, EMixup and CutMix support Forecasting and Classification with the Gradient learner.
