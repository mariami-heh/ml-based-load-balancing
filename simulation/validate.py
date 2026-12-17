"""Check the simulator against queueing theory (M/G/2 queue).

All requests go to one server. Its mean response time is compared with the
Allen-Cunneen approximation, which needs no simulation.
"""
import numpy as np

from . import config as c
from .policies import RoundRobin
from .simulator import run

SERVER = 1            # the 58 ms server
RATE = 20.0           # requests per second
DURATION_S = 20_000   # long run, so that random variation is small
SEED = 2


class OneServer(RoundRobin):
    """Sends every request to the same server."""

    def choose(self, candidates, x):
        return SERVER


def theory_ms():
    service = c.BASE_SERVICE_MS[SERVER] / 1000
    load = RATE * service               # average number of busy workers
    rho = load / 2                      # utilisation of the two workers
    # Erlang C for two workers: probability that a request has to wait
    top = load ** 2 / 2 / (1 - rho)
    p_wait = top / (1 + load + top)
    cv2 = np.exp(c.SERVICE_NOISE_SIGMA ** 2) - 1   # variability of service time
    wait = p_wait * service / (2 * (1 - rho)) * (1 + cv2) / 2
    return (service + wait) * 1000


def main():
    assert c.WORKERS == 2, "the formula is written for two workers"
    scenario = dict(rate=[(0, RATE)], slow=[], down=[])
    simulated = np.nanmean(run(OneServer(), scenario, DURATION_S, SEED)["rt"])
    expected = theory_ms()
    print(f"theory:     {expected:.1f} ms")
    print(f"simulation: {simulated:.1f} ms")
    print(f"difference: {100 * abs(simulated / expected - 1):.2f}%")


if __name__ == "__main__":
    main()
