"""All parameters of the synthetic simulation live here."""

# --- Virtual backend servers -------------------------------------------------
BASE_SERVICE_MS = (35.0, 58.0, 88.0)  # mean processing time of one request
WORKERS = 2                           # requests a server processes in parallel
SERVICE_NOISE_SIGMA = 0.25            # log-normal noise on processing time

# --- Load balancer / monitoring ----------------------------------------------
METRIC_INTERVAL_S = 1.0   # CPU and RAM are sampled once per second (so they lag)
HEALTH_INTERVAL_S = 2.0   # health check period
CONNECT_FAIL_MS = 20.0    # time lost before a refused connection is retried
EWMA_ALPHA = 0.2          # smoothing of the "recent response time" feature
RATE_WINDOW_S = 2.0       # window for the incoming request rate feature

# --- Evaluation scenarios ------------------------------------------------------
# rate:  (start_s, requests per second) steps
# slow:  (server, start_s, end_s, slowdown factor)
# down:  (server, start_s, end_s)
# base_ms: optional, replaces BASE_SERVICE_MS
DURATION_S = 300.0
SCENARIOS = {
    "normal": dict(rate=[(0, 40)], slow=[], down=[]),
    "degraded": dict(rate=[(0, 40)], slow=[(0, 100, 200, 2.5)], down=[]),
    "spike": dict(rate=[(0, 30), (100, 70), (200, 30)], slow=[], down=[]),
    "failure": dict(rate=[(0, 40)], slow=[], down=[(1, 100, 200)]),
    "equal": dict(rate=[(0, 40)], slow=[], down=[], base_ms=(58.0, 58.0, 58.0)),
}

# --- Seeds: the three groups never overlap --------------------------------------
DATASET_SEEDS = range(0, 90)          # runs used to build the MLP dataset
EVAL_SEEDS = range(1000, 1010)        # runs used to compare the algorithms
MLP_SEED = 42

FEATURES = ("cpu", "ram", "active", "rate", "recent_rt")
