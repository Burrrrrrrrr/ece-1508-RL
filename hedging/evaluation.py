"""Compare complete terminal returns on the same weighted set of requests."""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Score:
    paths: int
    mean_net_bp: float
    loss_cvar95_bp: float
    score_bp: float


def score(returns, weights):
    """Returns are net fractions of initial capital. Allocate fractional tail weight at the boundary."""
    values = np.asarray(returns, dtype=float) * 10_000
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.shape != values.shape or not len(values):
        raise ValueError("Provide one return and one weight per path")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Terminal returns must be finite and path weights positive")
    weights = weights / weights.sum()
    order = np.argsort(values)
    sorted_weights = weights[order]
    tail_weights = np.minimum(
        sorted_weights, np.maximum(0, 0.05 - (np.cumsum(sorted_weights) - sorted_weights))
    )
    mean = float(weights @ values)
    loss = float(-(tail_weights @ values[order]) / 0.05)
    return Score(len(values), mean, loss, mean - loss)


def compare_csv(path: Path):
    """Rows: request_id, method, net_return, optional weight. Include replay seed in request_id for repeated draws."""
    methods = {}
    weights = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key, method = row["request_id"], row["method"]
            returns = methods.setdefault(method, {})
            weight = float(row.get("weight") or 1)
            if key in returns or weight != weights.setdefault(key, weight):
                raise ValueError(f"Repeated path or inconsistent weight for {method}, {key}")
            returns[key] = float(row["net_return"])
    if not methods:
        raise ValueError("Empty evaluation file")
    result = {}
    for method, group in methods.items():
        if group.keys() != weights.keys():
            raise ValueError(f"{method} did not score the full matched path set")
        result[method] = asdict(score([group[k] for k in weights], list(weights.values())))
    return result
