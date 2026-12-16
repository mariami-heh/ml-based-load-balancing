"""Build the synthetic dataset, train the MLP and evaluate its predictions."""
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import config as c
from .policies import MLPRouting, WeightedRandom
from .simulator import run

RESULTS = Path(__file__).resolve().parent.parent / "results"
RUN_S = 120.0
ROWS_PER_RUN = 700


def random_scenario(rng):
    """Random load and random slowdowns, different from the test scenarios."""
    t1, t2 = np.sort(rng.uniform(0, RUN_S, 2))
    return dict(
        rate=[(0, rng.uniform(15, 70)), (RUN_S / 2, rng.uniform(15, 70))],
        slow=[(int(rng.integers(3)), t1, t2, rng.uniform(1.0, 3.0))],
        down=[])


def build_dataset():
    X, y, groups = [], [], []
    for seed in c.DATASET_SEEDS:
        rng = np.random.default_rng(10_000 + seed)
        r = run(WeightedRandom(), random_scenario(rng), RUN_S, seed)
        idx = rng.choice(len(r["rt"]), ROWS_PER_RUN, replace=False)
        X.append(r["features"][idx]); y.append(r["rt"][idx])
        groups.append(np.full(ROWS_PER_RUN, seed))
    return np.concatenate(X), np.concatenate(y), np.concatenate(groups)


def scores(y, pred):
    return dict(mae_ms=mean_absolute_error(y, pred),
                median_ae_ms=median_absolute_error(y, pred), r2=r2_score(y, pred),
                mape_pct=float(np.mean(np.abs(pred - y) / y) * 100))


def main():
    X, y, g = build_dataset()
    with open(RESULTS / "dataset.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", *c.FEATURES, "response_time_ms"])
        for gi, xi, yi in zip(g, X, y):
            w.writerow([gi, *np.round(xi, 2), round(yi, 2)])

    # Split by whole simulation runs: neighbouring requests of one run are
    # almost identical, so a random row split would leak test data.
    train, val, test = g < 60, (g >= 60) & (g < 75), g >= 75
    scaler = StandardScaler().fit(X[train])          # fitted on train only
    Z, logy = scaler.transform(X), np.log(y)

    best = None
    for alpha in (1e-4, 1e-2, 1.0):                  # chosen on validation only
        mlp = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=alpha,
                           max_iter=200, early_stopping=True, random_state=c.MLP_SEED)
        mlp.fit(Z[train], logy[train])
        mae = mean_absolute_error(y[val], np.exp(mlp.predict(Z[val])))
        print(f"alpha={alpha}: validation MAE {mae:.2f} ms")
        if best is None or mae < best[0]:
            best = (mae, alpha, mlp)
    _, alpha, mlp = best

    pred = np.exp(mlp.predict(Z[test]))
    fast = np.exp(MLPRouting((scaler, mlp)).predict_log(X[test]))
    assert np.allclose(pred, fast)
    light = X[test][:, 2] <= 10
    out = dict(rows=dict(train=int(train.sum()), val=int(val.sum()), test=int(test.sum())),
               alpha=alpha, epochs=mlp.n_iter_, mlp=scores(y[test], pred),
               baseline_recent_rt=scores(y[test], X[test][:, 4]),
               # the same scores without overloaded servers (long queues)
               light_rows=int(light.sum()),
               mlp_light=scores(y[test][light], pred[light]),
               baseline_recent_rt_light=scores(y[test][light], X[test][light, 4]),
               baseline_train_mean=scores(y[test], np.full(test.sum(), y[train].mean())))
    (RESULTS / "model_metrics.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(RESULTS / "test_predictions.npz", y=y[test], pred=pred)
    joblib.dump((scaler, mlp), RESULTS / "mlp.joblib")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
