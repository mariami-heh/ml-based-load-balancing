"""Discrete-event simulation of one load balancer and several backend servers.

Nothing here touches a real server: CPU, RAM and processing times are synthetic.
"""
import heapq
from collections import deque

import numpy as np

from . import config as c

ARRIVE, FINISH, METRICS, HEALTH, CRASH = range(5)


class Server:
    def __init__(self, base_ms):
        self.base_ms = base_ms
        self.queue = deque()
        self.running = {}         # request id -> start time
        self.active = 0           # sent by the balancer and not answered yet
        self.busy_ms = 0.0        # worker time used in the current metric window
        self.window_start = 0.0
        self.cpu = 0.0
        self.ram = 30.0
        self.recent_rt = base_ms  # smoothed response time seen by the balancer
        self.healthy = True       # what the balancer believes
        self.epoch = 0            # increases on crash, invalidates old events


def generate_workload(scenario, duration, rng):
    """Poisson arrivals plus one noise factor per request.

    It is generated before routing, so every algorithm gets the same requests.
    """
    steps = scenario["rate"]
    times = []
    for k, (start, rate) in enumerate(steps):
        end = steps[k + 1][0] if k + 1 < len(steps) else duration
        n = rng.poisson(rate * (end - start))
        times.append(np.sort(rng.uniform(start, end, n)))
    arrivals = np.concatenate(times)
    s = c.SERVICE_NOISE_SIGMA
    noise = rng.lognormal(-s * s / 2, s, len(arrivals))  # mean is 1
    return arrivals, noise


def run(policy, scenario, duration, seed):
    """Simulate one run. Returns a dict with one entry per request."""
    work_rng, metric_rng, policy_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    arrivals, noise = generate_workload(scenario, duration, work_rng)
    n = len(arrivals)
    servers = [Server(b) for b in scenario.get("base_ms", c.BASE_SERVICE_MS)]
    policy.reset(len(servers), policy_rng)

    rt = np.full(n, np.nan)             # NaN means the request failed
    chosen = np.full(n, -1)
    feats = np.zeros((n, len(c.FEATURES)))
    recent_arrivals = deque()

    def is_down(s, t):
        return any(s == d and a <= t < b for d, a, b in scenario["down"])

    def slowdown(s, t):
        f = 1.0
        for d, a, b, factor in scenario["slow"]:
            if d == s and a <= t < b:
                f *= factor
        return f

    events = [(t, i, ARRIVE, i, 0, 0) for i, t in enumerate(arrivals)]
    tick = n
    for step, kind in ((c.METRIC_INTERVAL_S, METRICS), (c.HEALTH_INTERVAL_S, HEALTH)):
        for t in np.arange(step, duration, step):
            events.append((t, tick, kind, 0, 0, 0)); tick += 1
    for d, a, _ in scenario["down"]:
        events.append((a, tick, CRASH, 0, d, 0)); tick += 1
    heapq.heapify(events)

    def start_next(s, t):
        nonlocal tick
        sv = servers[s]
        while sv.queue and len(sv.running) < c.WORKERS:
            i = sv.queue.popleft()
            sv.running[i] = t
            ms = sv.base_ms * slowdown(s, t) * noise[i]
            heapq.heappush(events, (t + ms / 1000, tick, FINISH, i, s, sv.epoch))
            tick += 1

    while events:
        t, _, kind, i, s, epoch = heapq.heappop(events)

        if kind == ARRIVE:
            recent_arrivals.append(arrivals[i])
            while recent_arrivals[0] < t - c.RATE_WINDOW_S:
                recent_arrivals.popleft()
            rate = len(recent_arrivals) / c.RATE_WINDOW_S
            x = np.array([[v.cpu, v.ram, v.active, rate, v.recent_rt] for v in servers])
            candidates = [k for k, v in enumerate(servers) if v.healthy]
            delay = 0.0
            while candidates:
                k = policy.choose(candidates, x)
                if not is_down(k, t):
                    break
                # Connection refused: fall back to one of the other servers.
                candidates.remove(k)
                delay += c.CONNECT_FAIL_MS / 1000
            else:
                continue                # nobody can serve it: failed request
            sv = servers[k]
            chosen[i], feats[i] = k, x[k]
            sv.active += 1
            sv.queue.append(i)
            rt[i] = delay * 1000        # completed in FINISH
            start_next(k, t)

        elif kind == FINISH:
            sv = servers[s]
            if epoch != sv.epoch:
                continue                # the server crashed in the meantime
            begin = sv.running.pop(i)
            sv.busy_ms += (t - max(begin, sv.window_start)) * 1000
            sv.active -= 1
            rt[i] += (t - arrivals[i]) * 1000
            sv.recent_rt += c.EWMA_ALPHA * (rt[i] - sv.recent_rt)
            start_next(s, t)

        elif kind == METRICS:
            for k, sv in enumerate(servers):
                if is_down(k, t):
                    continue            # no answer: the last known values stay
                w0 = sv.window_start
                busy = sv.busy_ms + sum(t - max(b, w0) for b in sv.running.values()) * 1000
                util = busy / (c.WORKERS * (t - w0) * 1000)
                sv.cpu = float(np.clip(5 + 90 * util + metric_rng.normal(0, 3), 0, 100))
                sv.ram = float(np.clip(30 + 2.5 * sv.active + metric_rng.normal(0, 2), 0, 100))
                sv.busy_ms, sv.window_start = 0.0, t

        elif kind == HEALTH:
            for k, sv in enumerate(servers):
                sv.healthy = not is_down(k, t)

        elif kind == CRASH:
            sv = servers[s]
            for j in list(sv.running) + list(sv.queue):
                rt[j] = np.nan          # requests inside the server are lost
            sv.running.clear(); sv.queue.clear()
            sv.active, sv.busy_ms = 0, 0.0
            sv.epoch += 1

    return dict(arrivals=arrivals, rt=rt, server=chosen, features=feats)
