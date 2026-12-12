# Outside KairoTS

Your own models, strategies, datasets and other components can live in your own project.
Install KairoTS as a dependency, write the classes in your own files, and select them by name like built-in ones.
Nothing is copied into a clone of KairoTS.

```bash
pip install git+https://github.com/neko941/KairoTS   # until a PyPI release
pip install kairots                                   # after a PyPI release
```

A class follows the same contract as a file inside the package: the page of its category says what it defines.
Its class name is its name, and its `Config.name` defaults to that name.
A name already used by KairoTS or another installed package is rejected.

## One file

Register the classes, then hand the command line to KairoTS.
`kairots.main()` is `python -m kairots`: configs, sweeps, seeds, `--run`, `--seed`, resume and `--namespace.field value` overrides all work.

```python
# my_method.py
from dataclasses import dataclass

import torch
from torch import Tensor, nn

import kairots
from kairots.models.base import Model
from kairots.strategies.FedAvg import FedAvg


@kairots.register(category="models")
class TinyMLP(Model):
    @dataclass(kw_only=True)
    class Config:
        name: str = "TinyMLP"
        head: str = "Forecasting"
        input_length: int = 96  # filled from the data
        output_length: int = 24
        input_channels: int = 7
        hidden: int = 32

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.layers = nn.Sequential(
            nn.Linear(config.input_length, config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.output_length),
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return self.layers(batch_x.transpose(1, 2)).transpose(1, 2)


@kairots.register(category="strategies")
class FedMedian(FedAvg):
    @dataclass(kw_only=True)
    class Config(FedAvg.Config):
        name: str = "FedMedian"

    def aggregate(self, *, uplinks, global_params):
        return {
            key: torch.stack([m.tensors[key] for m in uplinks]).median(dim=0).values
            for key in uplinks[0].tensors
        }


if __name__ == "__main__":
    kairots.main()
```

```bash
python my_method.py --config my_config.json --model.name TinyMLP --strategy.name FedMedian
```

## Two files

Keep the classes in one file and run them from another with the Python API.
Importing the first file registers its classes.

```python
# run.py
import my_components  # registers TinyMLP and FedMedian

import kairots

experiment = kairots.Experiment.from_dict(
    values={
        "task": {"name": "Forecasting"},
        "data": {
            "source": {"name": "ETDataset", "variant": "hourly"},
            "split": {"input_length": 96, "output_length": 24},
        },
        "model": {"name": "TinyMLP"},
        "strategy": {"name": "FedMedian", "iterations": 3},
    }
)
result = kairots.run(experiment=experiment)
print(result.run_dir)
```

`register` also takes the class as an argument: `kairots.register(category="models", component=TinyMLP)`.
`kairots.registry.unregister(category="models", name="TinyMLP")` removes a registered class.

## A package of your own

A package can declare its components in its `pyproject.toml` instead of calling `register`.
After `pip install`, KairoTS lists and runs them like its own, `python -m kairots --config` included.
Listing reads their source with `ast` and imports nothing, as it does for built-in files.

```toml
[project]
name = "my-method"
dependencies = ["kairots"]

[project.entry-points."kairots.models"]
TinyMLP = "my_method.components:TinyMLP"

[project.entry-points."kairots.strategies"]
FedMedian = "my_method.components:FedMedian"
```

The group is `kairots.` and the category with dots: `kairots.data.sources`, `kairots.metrics`, `kairots.runtime.executors`.
Each entry is `ClassName = "module:ClassName"`, with the same name on both sides.

## Ray workers

Registered classes travel to Ray workers with the run, so `runtime.name: "Ray"` works for classes defined in a script run as `__main__`.
Classes in an importable module are imported by the workers instead; a module beside the script is importable because Ray workers start in the same directory.

## Examples

The repository's `examples/` directory has the three shapes, and each one runs.

| Example | Shape | Run |
|---|---|---|
| `single_file.py` | model, strategy and the command line in one file | `python single_file.py --config single_file.json` |
| `two_files/` | model, strategy and an offline dataset in `components.py`, run from `run.py` | `python run.py` |
| `package/` | a package that declares a model and a strategy as entry points | `pip install ./package` then `python -m kairots --config package/config.json` |
