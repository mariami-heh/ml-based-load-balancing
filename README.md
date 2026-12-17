# ML-based load balancing

Bachelor project: an HTTP load balancer that uses a small neural network (MLP) to
predict the response time of each backend server and routes requests accordingly.

**Current stage: synthetic simulation.** The numbers in `results/` come from a
software simulation. They are not measurements of Docker containers or real servers.

## Run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m simulation.validate     # simulator vs queueing theory
python -m simulation.train        # dataset, MLP training, prediction error
python -m simulation.experiment   # Round Robin vs Least Connections vs MLP
python -m simulation.plots        # figures
```

It takes about a minute. Seeds are fixed, so the results are reproducible.

## Files

| Path | Content |
|---|---|
| `simulation/config.py` | all parameters, scenarios and seeds |
| `simulation/simulator.py` | discrete-event simulation of balancer and servers |
| `simulation/validate.py` | check of the simulator against queueing theory |
| `simulation/policies.py` | routing algorithms |
| `simulation/train.py` | dataset generation and MLP training |
| `simulation/experiment.py` | comparison of the algorithms |
| `simulation/plots.py` | figures |
| `results/` | dataset, metrics, per-run results, figures |

## Next stages

1. FastAPI backends and a Round Robin balancer in Docker Compose
2. Least Connections, health checks, fallback
3. Real metrics collection and retraining of the MLP
4. Load tests with Locust, comparison with the simulation
