# Augmentations

An input augmentation changes `batch_x` only and never changes targets, validation data or test data.
Mixup, EMixup and CutMix also pair targets and weight both losses with their sampled mixing ratio.
The worker uses the job's seeded generator, so Serial and Ray draw identical transforms.
Augmentation is off unless `data.augmentation` is set.

**Copy:** `src/kairots/augmentations/Jitter.py` The registry includes Jitter, Hflip, Vflip, Scaling, Rotation, MagnitudeWarp, and RandomPerturbations.
It also includes TimeWarp, WindowSlice, WindowWarp, Permutation, Mixup, EMixup, and CutMix.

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
EMixup follows Nguyen et al. (2025).
It uses the skewed Beta(40, 0.5) ratio, vertical flip, and generating noise module.
