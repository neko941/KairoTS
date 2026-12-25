"""Measure forecasting errors across sequential domains.

Title: Benchmarking Catastrophic Forgetting Mitigation Methods in Federated Time Series Forecasting
Authors: Hallak and Kem
Venue: preprint
DOI: none
Preprint: arXiv:2510.21491v1
Code: none
ID: 2467
Family: Continual
Tasks: Forecasting

`matrix[i][j]` is the model's error after task `i` on task `j`'s test windows.
Lower is better.
The error is defined for `j <= i`, as in Hallak and Kem (arXiv 2510.21491).
"""


def forecasting_summary(*, matrix: list[list[float]]) -> dict[str, float]:
    """AF = mean_{j<N}(P[N,j] - P[j,j]); AP = mean_j P[j,j]; AvgPerf = mean_j P[N,j]."""
    last = matrix[-1]
    diagonal = [row[task] for task, row in enumerate(matrix)]
    return {
        "AF": sum(last[task] - diagonal[task] for task in range(len(last) - 1))
        / (len(last) - 1),
        "AP": sum(diagonal) / len(diagonal),
        "AvgPerf": sum(last) / len(last),
    }
