"""Run the components of `components.py`: `python run.py`."""

import components  # noqa: F401  (importing it registers TinyMLP, FedMedian, SineWaves)

import kairots

experiment = kairots.Experiment.from_dict(
    values={
        "data": {
            "source": {"name": "SineWaves", "batch_size": 16},
            "split": {"input_length": 24, "output_length": 6},
        },
        "model": {"name": "TinyMLP", "hidden": 16},
        "strategy": {"name": "FedMedian", "iterations": 3},
        "runtime": {"device": "cpu"},
    }
)
result = kairots.run(experiment=experiment)
print(result.run_dir)
