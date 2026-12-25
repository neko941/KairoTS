"""Per-step anomaly scoring shared by the thresholded and the ranked protocols."""

from abc import abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from kairots.evaluation.base import Scoring, metric_config
from kairots.registry import get, info


@dataclass(kw_only=True)
class AnomalyScoring:
    # What the test metrics receive, as their NEEDS name it.
    GIVES: ClassVar[tuple[str, ...]] = ()

    @dataclass(kw_only=True)
    class Config(Scoring.Config):
        name: str = "AnomalyScoring"

    @classmethod
    def validate(cls, *, experiment: Any) -> None:
        """Refuse metrics that read something this protocol does not produce."""
        for name in experiment.evaluation.metrics.get("test", ()):
            needs = info(category="metrics", name=name).get("NEEDS", ())
            if not set(needs) & set(cls.GIVES):
                raise ValueError(
                    f"{cls.__name__} gives metrics {cls.GIVES}, but {name} needs {needs}"
                )

    def __init__(self, *, config: Config, loss_function: Any) -> None:
        self.config = config
        self.loss_function = loss_function

    def _scores(
        self,
        *,
        model: nn.Module,
        values: Tensor,
        windows: list[tuple[int, int]],
        experiment: Any,
        view: Any,
        task: Any,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Per-step scores and labels in window order, plus loss sum and count."""
        input_length, output_length, offset_length = experiment.lengths()
        scores: list[Tensor] = []
        labels: list[Tensor] = []
        loss_sum = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        scorer: Any = getattr(model, "anomaly_scores", None)
        if scorer is not None:
            scorer_model: Any = model
            scorer_model.start_series()
        for batch_x, batch_y in view.batches(
            values=values,
            windows=windows,
            input_length=input_length,
            output_length=output_length,
            offset_length=offset_length,
            batch_size=experiment.data.source.batch_size,
            shuffle=False,
            generator=torch.Generator(),
        ):
            labels.append(batch_y[..., -1].reshape(-1))
            batch_x, batch_y = task.prepare(
                batch_x=batch_x, batch_y=batch_y, output_length=output_length
            )
            batch_x = batch_x.to(device=device)
            batch_y = batch_y.to(device=device)
            if scorer is not None:
                scores.append(scorer(series=batch_y.flatten(0, 1)))
                loss_sum += scores[-1].sum()
                count += len(scores[-1])
                continue
            prediction = model(batch_x=batch_x)
            loss_sum += self.loss_function(prediction=prediction, target=batch_y) * (
                batch_y.numel()
            )
            count += batch_y.numel()
            scores.append((prediction - batch_y).square().mean(dim=-1).reshape(-1))
        empty = torch.zeros(0)
        return (
            torch.cat(scores).cpu() if scores else empty,
            torch.cat(labels) if labels else empty,
            loss_sum,
            count,
        )

    @abstractmethod
    def _predictions(
        self,
        *,
        phase: str,
        scores: Tensor,
        labels: Tensor,
        splits: dict[str, list[tuple[int, int]]],
        score: Any,
    ) -> tuple[Tensor, Tensor]:
        """What the test metrics compare with the labels, and those labels.

        `score` runs `_scores` on another phase's windows of the same client."""

    def evaluate(
        self,
        *,
        phase: str,
        model: nn.Module,
        clients: list[tuple[Tensor, dict[str, list[tuple[int, int]]]]],
        parameters: list[dict[str, Tensor]] | None = None,
        experiment: Any,
        view: Any,
        task: Any,
        device: torch.device,
    ) -> tuple[dict[str, float], list[dict[str, float]]]:
        metric_types = {
            name.lower(): get(category="metrics", name=name)
            for name in self.config.metrics.get(phase, ())
        }
        pooled = {
            name: metric_type(
                config=metric_config(
                    metric_type=metric_type,
                    name=name,
                    options=self.config.metric_options,
                )
            )
            for name, metric_type in metric_types.items()
        }
        loss_name = self.config.loss.lower()
        loss_total = torch.zeros((), device=device)
        count_total = torch.zeros((), device=device)
        rows: list[dict[str, float]] = []
        model.eval()
        with torch.no_grad():
            for index, (values, splits) in enumerate(clients):
                if parameters is not None:
                    model.load_state_dict(parameters[index])
                if not splits[phase]:
                    rows.append({})
                    continue
                scores, labels, loss_sum, count = self._scores(
                    model=model,
                    values=values,
                    windows=splits[phase],
                    experiment=experiment,
                    view=view,
                    task=task,
                    device=device,
                )
                row = {loss_name: float((loss_sum / count).item())}
                loss_total += loss_sum
                count_total += count
                if metric_types:
                    predicted, labels = self._predictions(
                        phase=phase,
                        scores=scores,
                        labels=labels,
                        splits=splits,
                        score=partial(
                            self._scores,
                            model=model,
                            values=values,
                            experiment=experiment,
                            view=view,
                            task=task,
                            device=device,
                        ),
                    )
                    for name, metric_type in metric_types.items():
                        metric = metric_type(
                            config=metric_config(
                                metric_type=metric_type,
                                name=name,
                                options=self.config.metric_options,
                            )
                        )
                        metric.update(prediction=predicted, target=labels)
                        row[name] = metric.compute()
                        pooled[name].merge(other=metric)
                rows.append(row)
        scored = [row for row in rows if row]
        if not scored:
            raise ValueError(f"{phase} evaluation has no eligible windows")
        metrics = {f"pooled_{loss_name}": float((loss_total / count_total).item())}
        metrics.update({f"pooled_{name}": pooled[name].compute() for name in pooled})
        for name in scored[0]:
            # An undefined client score (NaN F1: no anomalies, no alarms) is skipped.
            defined = [row[name] for row in scored if row[name] == row[name]]
            metrics[f"mean_client_{name}"] = (
                sum(defined) / len(defined) if defined else float("nan")
            )
        return metrics, rows
