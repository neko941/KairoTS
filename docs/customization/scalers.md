# Scalers

A scaler normalizes each client's values.
It is fitted on that client's **train period only**, so validation and test never leak into it.

**Copy:** `src/kairots/scalers/Standard.py`

```mermaid
flowchart LR
    train["one client's train rows"] --> fit["fit mean and scale"]
    fit --> transform["scale train, validation and test"]
    transform --> model["model"]
    model --> scaled["scores on scaled values"]
    model -->|evaluation.inverse| raw["test scores in raw units"]
    fit -.->|undo| raw
```

| Scaler | Each channel becomes |
|---|---|
| `Standard` | zero mean and unit variance over the train rows |
| `MinMax` | the train range mapped to [0, 1] |
| `Identity` | unchanged |

## Contract

| Member | Purpose |
|---|---|
| `Config` | nested dataclass, `name` first |
| `fit(*, values, config) -> Scaler` | classmethod; per-channel statistics from train rows |
| `validate_values(*, values, config, source, client, channels)` | optional; validates all client rows before split filtering |
| `transform(*, values)`, `inverse_transform(*, values)` | apply and undo |
| `mean`, `scale` | fitted statistics, stored in the prepared split summary |

## Select it

```json
"data": {"scaler": {"name": "Standard"}}
```

Standard rejects null or NaN values by default, including validation and test rows.
The error identifies the source, client and channel.
To retain missing observations for a model that reads masks, select `"imputation": "masked"`.
Statistics skip missing entries.
An unobserved channel keeps mean 0 and scale 1.
Values stay NaN.
This does not fill values.
`MinMax` maps each channel's train range to [0, 1] and handles missing values like Standard.
Irregular sources require this mode.
Omitted values are filled by their requirement.
An explicit conflicting value is rejected.
