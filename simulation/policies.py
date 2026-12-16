"""Routing algorithms. `choose` gets the healthy servers and their metrics."""
import numpy as np

ACTIVE = 2  # column of the feature matrix


class RoundRobin:
    name = "Round Robin"

    def reset(self, n_servers, rng):
        self.n, self.last = n_servers, -1

    def choose(self, candidates, x):
        while True:
            self.last = (self.last + 1) % self.n
            if self.last in candidates:
                return self.last


class LeastConnections:
    name = "Least Connections"

    def reset(self, n_servers, rng):
        self.rng = rng

    def choose(self, candidates, x):
        low = min(x[k, ACTIVE] for k in candidates)
        ties = [k for k in candidates if x[k, ACTIVE] == low]
        return ties[self.rng.integers(len(ties))]


class WeightedLeastConnections:
    """Reference method: is told the true nominal speed of every server."""
    name = "Weighted LC"

    def __init__(self, base_ms):
        self.base_ms = np.array(base_ms)

    def reset(self, n_servers, rng):
        pass

    def choose(self, candidates, x):
        cost = (x[candidates, ACTIVE] + 1) * self.base_ms[candidates]
        return candidates[int(np.argmin(cost))]


class WeightedRandom:
    """Only used to collect training data, so that all states are visited."""
    name = "Weighted Random"

    def reset(self, n_servers, rng):
        self.rng = rng
        self.w = rng.dirichlet([4.0] * n_servers)

    def choose(self, candidates, x):
        w = self.w[candidates]
        return candidates[self.rng.choice(len(candidates), p=w / w.sum())]


class MLPRouting:
    """Sends the request to the server with the lowest predicted response time."""
    name = "MLP"

    def __init__(self, model):
        scaler, mlp = model
        self.mean, self.scale = scaler.mean_, scaler.scale_
        self.layers = list(zip(mlp.coefs_, mlp.intercepts_))

    def reset(self, n_servers, rng):
        pass

    def predict_log(self, x):
        # Same as mlp.predict, without the per-call overhead of scikit-learn.
        h = (x - self.mean) / self.scale
        for w, b in self.layers[:-1]:
            h = np.maximum(h @ w + b, 0)
        w, b = self.layers[-1]
        return (h @ w + b).ravel()

    def choose(self, candidates, x):
        return candidates[int(np.argmin(self.predict_log(x[candidates])))]
