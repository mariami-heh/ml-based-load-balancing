"""Compare the routing algorithms on identical synthetic workloads."""
import csv
import json

import joblib
import numpy as np

from . import config as c
from .policies import (LeastConnections, MLPRouting, RoundRobin,
                       WeightedLeastConnections)
from .simulator import run
from .train import RESULTS

METRICS = ("mean_ms", "p95_ms", "throughput_rps", "failed_pct",
           "share_1", "share_2", "share_3")


def summarize(r):
    ok = ~np.isnan(r["rt"])
    rt, n = r["rt"][ok], len(ok)
    share = [100 * float(np.mean(r["server"][r["server"] >= 0] == k)) for k in range(3)]
    return (rt.mean(), np.percentile(rt, 95), ok.sum() / c.DURATION_S,
            100 * (n - ok.sum()) / n, *share)


def main():
    mlp = MLPRouting(joblib.load(RESULTS / "mlp.joblib"))
    rows, summary = [], {}
    for sc_name, sc in c.SCENARIOS.items():
        summary[sc_name] = {}
        wlc = WeightedLeastConnections(sc.get("base_ms", c.BASE_SERVICE_MS))
        for p in (RoundRobin(), LeastConnections(), mlp, wlc):
            vals = np.array([summarize(run(p, sc, c.DURATION_S, s)) for s in c.EVAL_SEEDS])
            rows += [[sc_name, p.name, s, *np.round(v, 4)] for s, v in zip(c.EVAL_SEEDS, vals)]
            summary[sc_name][p.name] = {
                m: dict(mean=float(vals[:, j].mean()), std=float(vals[:, j].std(ddof=1)))
                for j, m in enumerate(METRICS)}
            d = summary[sc_name][p.name]
            print(f"{sc_name:9} {p.name:18} " + "  ".join(
                f"{m}={d[m]['mean']:.2f}±{d[m]['std']:.2f}" for m in METRICS))
    with open(RESULTS / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "algorithm", "seed", *METRICS])
        w.writerows(rows)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
