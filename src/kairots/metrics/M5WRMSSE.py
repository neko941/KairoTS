"""Official M5 Accuracy WRMSSE over all 12 hierarchy levels.

Error type: Scaled (RMSSE per series)
Symmetry: Symmetric; over- and under-forecasts count the same.
Optimal for: Mean
Caveat: Each series is scaled by the in-sample MSE of the one-step naive benchmark; RMSSE is the M5 competition's measure.
Error source: https://arxiv.org/abs/2203.10716 Eqs. 49-50

This is `WRMSSE` configured for M5.
The 30,490 product-store series are summed into the 42,840 official rows.
It uses the supplied validation/evaluation weights.
Each row's RMSSE scale comes from training differences after its first positive sale (the M5 `Estimate WRMSSE.R`).
It needs the complete `M5` source as one client, with `fold` set to `validation` or `evaluation`.
`configs/reproduce/M5/TableB-Naive.json` scores 1.7520099 on the final fold, where the M5 paper's Appendix B reports 1.752.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kairots.data.sources.M5 import (
    SERIES_COUNT,
    aggregation,
    read_sales,
    rmsse_scales,
)
from kairots.metrics.WRMSSE import WRMSSE, HierarchyContext


class M5WRMSSE(WRMSSE):
    GROUP = "Point forecast > Scaled"
    CONTEXT = "wrmsse_context"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "wrmsse_context")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(WRMSSE.Config):
        name: str = "M5WRMSSE"

    @classmethod
    def prepare_context(cls, *, experiment: Any) -> M5Context:
        if getattr(experiment.data.source, "combine", None) is not None:
            raise ValueError(
                "M5WRMSSE scores the M5 series themselves; drop source.combine"
            )
        source = experiment.data.source
        if source.fold not in {"validation", "evaluation"}:
            raise ValueError("M5WRMSSE requires the M5 source and a valid fold")
        fold = source.fold
        root = Path(source.raw_path)
        train = read_sales(path=root / f"sales_train_{fold}.csv")
        hierarchy = aggregation(
            weights_path=root / f"weights_{fold}.csv", identifiers=train.identifiers
        )
        if hierarchy.bottom_count != SERIES_COUNT or len(hierarchy.weights) != 42_840:
            raise ValueError("M5WRMSSE source has an incomplete hierarchy")
        return M5Context(
            row_offsets=hierarchy.row_offsets,
            column_indices=hierarchy.column_indices,
            weights=hierarchy.weights,
            levels=hierarchy.levels,
            bottom_count=hierarchy.bottom_count,
            scales=rmsse_scales(hierarchy=hierarchy, history=train.values.T),
        )


@dataclass(frozen=True)
class M5Context(HierarchyContext):
    forecast_length: int = 28
