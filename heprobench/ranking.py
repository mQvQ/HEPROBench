"""Overview score and ranks of the benchmark (``python -m heprobench rank``).

Each metric is averaged over datasets and min-max normalized across methods,
with lower-is-better metrics inverted. Normalized metrics are averaged within
the image level and within the cell level, and the overview score is the mean of
the two level means, so that both levels contribute equally regardless of the
number of metrics. Ranks use the ``min`` method for ties. The cell-level rank is
the rank of the cell-level mean alone.

Robustness score: for each transfer target, SSIM, LPIPS (inverted) and Cell
AUROC are min-max normalized across methods; the score is the mean over all
targets and metrics.

Input: a long table with columns ``method``, ``dataset``, ``metric``, ``value``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

import pandas as pd

# metric: (higher is better, level)
METRICS: dict[str, tuple[bool, str]] = {
    "ssim": (True, "image"),
    "rmse": (False, "image"),
    "psnr": (True, "image"),
    "pixel_pcc": (True, "image"),
    "lpips": (False, "image"),
    "dists": (False, "image"),
    "cell_pcc": (True, "cell"),
    "f1": (True, "cell"),
    "auroc": (True, "cell"),
    "auprc": (True, "cell"),
    "balanced_accuracy": (True, "cell"),
}


def _minmax(values: pd.Series, higher_is_better: bool) -> pd.Series:
    span = values.max() - values.min()
    scaled = (values - values.min()) / span if span > 0 else values * 0.0
    return scaled if higher_is_better else 1 - scaled


def overview(long: pd.DataFrame, metrics: Mapping[str, tuple[bool, str]] = METRICS) -> pd.DataFrame:
    """Per-method dataset means, normalized metrics, level means, overview score and ranks."""
    data = long[long.metric.isin(list(metrics))]
    means = data.pivot_table(index="method", columns="metric", values="value", aggfunc="mean")
    present = [m for m in metrics if m in means.columns]
    normalized = pd.DataFrame({m: _minmax(means[m], metrics[m][0]) for m in present})
    image = [m for m in present if metrics[m][1] == "image"]
    cell = [m for m in present if metrics[m][1] == "cell"]
    result = means[present].add_prefix("mean_").join(normalized.add_prefix("norm_"))
    result["image_level"] = normalized[image].mean(1) if image else float("nan")
    result["cell_level"] = normalized[cell].mean(1) if cell else float("nan")
    result["overview_score"] = (result["image_level"] + result["cell_level"]) / 2
    result["overall_rank"] = result["overview_score"].rank(ascending=False, method="min").astype(int)
    result["cell_rank"] = result["cell_level"].rank(ascending=False, method="min").astype(int)
    for m in present:
        result[f"rank_{m}"] = means[m].rank(ascending=not metrics[m][0], method="min").astype(int)
    return result.sort_values("overall_rank")


def robustness(ood: pd.DataFrame) -> pd.DataFrame:
    """Mean normalized transfer score; ``ood`` has columns method, target, ssim, lpips, cell_auroc."""
    points: dict[str, list[float]] = {}
    for _, group in ood.groupby("target"):
        g = group.set_index("method")
        for column, higher in (("ssim", True), ("lpips", False), ("cell_auroc", True)):
            for method, value in _minmax(g[column], higher).items():
                points.setdefault(method, []).append(float(value))
    score = pd.Series({m: sum(v) / len(v) for m, v in points.items()}, name="robustness_score")
    return pd.DataFrame({"robustness_score": score, "robustness_rank": score.rank(ascending=False, method="min").astype(int)})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", required=True, help="Long table: method,dataset,metric,value")
    parser.add_argument("--ood-table", default=None, help="Optional: method,target,ssim,lpips,cell_auroc")
    parser.add_argument("--output", required=True, help="Output CSV")
    args = parser.parse_args(argv)
    result = overview(pd.read_csv(args.table))
    if args.ood_table:
        result = result.join(robustness(pd.read_csv(args.ood_table)))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output)
    print(json.dumps({"output": args.output, "ranking": result["overall_rank"].to_dict()}, indent=2))


if __name__ == "__main__":
    main()
