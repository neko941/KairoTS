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

## Shared blocks

A model imports nothing from another model's file (checked as M1).
The exception is inverted-attention variants importing `layers/InvertedTransformer.py`.
A block used by two or more models lives in `src/kairots/layers/`.
Each file holds one class named after the block.
Its docstring cites the paper.
Until a second model needs it, a block stays in its own model's file.
`layers/EEGMambaEncoder.py` serves `CGMambaNet` and `CLSPREQA`.
`layers/PositionalEmbedding.py` serves `TimesNet` and `Informer`.
`layers/Recurrent.py` serves `RNN`, `LSTM`, and `GRU`.
`layers/TemporalLinear.py` serves `Linear` and `NLinear`.

`layers/RevIN.py` serves `TiDE`, `TimeKAN`, `PatchTST`, `SegRNN`, `RWKVTS`, and the inverted-attention backbone.
[Official implementation](https://github.com/google-research/google-research/blob/3ef52111c1fabc301880818f5a547570e926a76b/tide/models.py)

## Contract

| Member | Purpose |
|---|---|
| `Config` | `name`, `head`, and the shape fields `input_length`, `output_length`, `input_channels` |
| `__init__(*, config)` | build the body and, for several tasks, `self.head` from `config.head` |
| head method, such as `forecasting(*, batch_x) -> Tensor` | one per task; `batch_x` is `[batch, input_length, channels]`; `forward` calls the selected one |

`input_length`, `output_length`, and `input_channels` are filled from the data config.
This applies when the model config leaves them out.
A `network` field receives the name, variant and path of a source that has a road graph, and `None` for any other source.
The model reads the roads with that source's `graph`.
A model that adds its own term to the training loss defines `additional_loss`.
A model whose decoder reads the true values in training declares `teacher = None`; `Gradient` puts each batch's target there before the forward pass.
Use the glossary names.
A port renames its source's variables (`seq_len` to `input_length`, `enc_in` to `input_channels`).

## Families

`GROUP` names the family and, where it has several kinds of model, the type inside it: `"Recurrent > xLSTM"`.
A model that combines families lists each in a tuple.

| Family | Types |
|---|---|
| `Recurrent` | `Standard cell` (RNN, LSTM, GRU), `xLSTM`, `RWKV`, `Irregular time`, `Reservoir` |
| `Transformer` | what one token stands for: `Time tokens`, `Patch tokens`, `Variate tokens`, `Feature tokens` |
| `Convolutional` | `Over time`, `Over images` (spectrograms or folded periods), `Random kernels` |
| `Linear` | `Trained` by gradient descent, `Regression`, `Fixed` |
| `MLP` | `Mixer`, `Gated`, `Dense encoder` |
| `Statistical` | `Exponential smoothing`, `Combination`, `Benchmark` |
| `Graph` | `Convolution`, `Attention` |
| `Generative` | `Diffusion` |

The other families have one level.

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
