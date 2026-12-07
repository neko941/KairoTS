# Python API

Infrastructure modules.
Each selectable component has its own page in the [component catalog](catalog.md).

```{eval-rst}
.. automodule:: kairots.registry
   :members:

.. automodule:: kairots.config.schema
   :members: Experiment

.. automodule:: kairots.runtime.orchestrator
   :members: fit, evaluate, run

.. automodule:: kairots.kernels
   :members:

.. automodule:: kairots.kernels.wkv5
   :members: wkv5

.. automodule:: kairots.kernels.mamba2
   :members: selective_scan
```

## Separate source fitting and target evaluation

```python
import json
from pathlib import Path

from kairots import Experiment, evaluate, fit

values = json.loads(Path("configs/examples/forecasting/ETDatasetHour.json").read_text())
source = Experiment.from_dict(values=values)
fitted = fit(experiment=source)

target = Experiment.from_dict(values=values)
result = evaluate(experiment=target, source_run=fitted.run_dir)
```

`fit()` exposes source `train` windows and validation `support` for checkpoint selection.
It withholds test windows and later series rows from worker data.
`evaluate()` accepts only a completed `fit()` artifact.
It loads the validation-selected checkpoint, or the final checkpoint when no validation selection exists.
It performs no target training and scores only target `test` query windows.
Frozen prediction and TTA updates receive query inputs.
Query labels go to metrics after prediction.
In the prequential protocol, query labels are released after scoring.
The run manifest records these permissions.
Use `run()` for the existing combined training-and-evaluation path.
An explicitly leaky historical selection option remains an opt-in of that API.
