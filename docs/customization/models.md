# Models

A model is one file, `models/<Name>.py`, laid out like every component (see [Component file layout](../reference/conventions.md#component-file-layout)).
The main class comes first; its private blocks follow it.

**Copy:** `src/kairots/models/Linear.py`

Each task is a head method, such as `forecasting` or `classification`.
`config.head` selects one, and `forward` calls it.
When tasks share a body, the selected task's layers live in `self.head`.
Tasks that run the same code then share one method under each name (`classification = forecasting`).
`self.head` is built from a private class per task, looked up in a `_HEADS` dictionary at the end of the file.
A task whose body output is already the answer uses the shared `PassThrough` head from `models/base.py`.
`TimesNet` and `DLinear` are larger examples.

```python
class Linear(Model):
    @dataclass(kw_only=True)
    class Config:
        name: str = "Linear"
        head: str = "Forecasting"
        ...

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.temporal = TemporalLinear(...)            # body, shared by every head
        self.head = _HEADS[config.head](config=config)  # the selected task's layers

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.head(features=self.temporal(batch_x=batch_x))

    classification = forecasting  # same path; self.head differs per task


class _Classification(nn.Module): ...

_HEADS = {"Forecasting": PassThrough, "Classification": _Classification}
```

The `head.` prefix lets strategies select the head or the body by parameter name.
`FedBABU` shares the body and keeps each client's head.
A head reads the main `Config`; it has no `Config` of its own.

`Informer` builds encoder values/marks and decoder values/marks from the packed forecasting input.
Set `task.calendar` to `MonthOfYear`, `DayOfMonth`, `DayOfWeek`, and `HourOfDay`, in that order.
Minute data can append `MinuteOfHour`.
Its `label_length` selects the decoder's observed history.
Future values become zero placeholders; future calendar marks are retained.
The model predicts every requested target channel jointly and requires `0 < label_length < input_length`.

`configs/examples/forecasting/ETDatasetHour-Informer.json` runs the ETTh1 member alone.
It uses a 96-to-96 setting, the paper's network widths, and eight fixed training epochs.
Its 60/20/20 chronological split and validation selection are a native sanity protocol, without paper early stopping.
It is not a reproduction of the paper's table or an interchangeable TSLib baseline.

## Shared blocks

A model imports nothing from another model's file (checked as M1).
The exception is inverted-attention variants importing `layers/InvertedTransformer.py`.
A block used by two or more models lives in `src/kairots/layers/`.
Each file holds one class named after the block.
Its docstring cites the paper.
Until a second model needs it, a block stays in its own model's file.
`layers/PositionalEmbedding.py` serves `TimesNet` and `Informer`.
`layers/Recurrent.py` serves `RNN`, `LSTM`, and `GRU`.
`layers/TemporalLinear.py` serves `Linear` and `NLinear`.

`layers/RevIN.py` serves `TiDE`, `TimeKAN`, `PatchTST`, `SegRNN`, `RWKVTS`, and the inverted-attention backbone.
TiDE uses the TSLib variant with an epsilon-stabilized scale.
Gradients flow through the scale, and it has no learned affine parameters.
The shared layer saves the history statistics during normalization and uses them to restore the forecast scale.
The official implementation learns an affine transform per series and replaces zero scale with one.
[Official implementation](https://github.com/google-research/google-research/blob/3ef52111c1fabc301880818f5a547570e926a76b/tide/models.py)

## Contract

| Member | Purpose |
|---|---|
| `Config` | `name`, `head`, and the shape fields `input_length`, `output_length`, `input_channels` |
| `__init__(*, config)` | build the body and, for several tasks, `self.head` from `config.head` |
| head method, such as `forecasting(*, batch_x) -> Tensor` | one per task; `batch_x` is `[batch, input_length, channels]`; `forward` calls the selected one |

`input_length`, `output_length`, and `input_channels` are filled from the data config.
This applies when the model config leaves them out.
Use the glossary names.
A port renames its source's variables (`seq_len` to `input_length`, `enc_in` to `input_channels`).

## Select it

```json
"model": {"name": "DLinear", "moving_average_kernel": 25}
```

## Test it

Compare a forward pass against the reference implementation's math on a fixed input.
See the DLinear tests in `tests/unit/models/test_DLinear.py`.

## Optional GPU kernels

Sequence scans that cannot be expressed cleanly via cuBLAS or cuDNN live in `src/kairots/kernels/<op>/`.
Each directory holds a pure-PyTorch `reference.py` oracle alongside `triton_kernel.py`.
Optional verbatim upstream `.cu`/`.cpp` sources sit in the same directory and load through `cuda_kernel.py`.
Runtime dispatch checks `HAS_TRITON`, `has_cuda_toolchain()`, and `dispatch_mode_active()`.
Kernels fall back automatically to PyTorch on CPU, missing backends, or active dispatch modes such as `FlopCounterMode`.
Parity tests in `tests/unit/kernels/` compare forward outputs and autograd gradients against `reference.py`.

## Initialization policies

A recipe constructor provides native starting values.
An optional policy changes them once on the canonical model before training.
See [Initialization policies](initializers.md) for the policy contract and steps to add one.
