# Verification protocol

The educational objectives are unchanged. The notebooks use the Gymnasium five-value step API, fixed seeds, finite episodes, and independent evaluation. Old outputs were cleared because they represented the previous implementations.

## Run locally or in CI

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

CI additionally validates notebook schemas and runs the notebooks with a Jupyter kernel using nbconvert. GitHub Actions sets `MPLBACKEND=Agg` and `RL_REQUIRE_GYM=1`. The latter makes a missing Gymnasium dependency an error instead of permitting an integration-test skip. The integration test executes the actual notebook cells in order with plotting noninteractive and TP1 manual mode disabled. No models or data are downloaded.

The test suite checks episode boundaries, the exploration floor, traffic flow conservation on both phases, valid states, repeatable training, PPO discounted returns, advantages, the clipping objective for positive and negative advantages, its numerical gradient, and normalized policy updates. Integration tests exercise the original environments and full configured training durations; success means the code runs and invariants hold, not that a policy has converged.

## Interpretation and remaining limitations

- TP1: GUI/manual control is optional and is not exercised by automated tests.
- TP2: reports success on 100 held-out episodes for each policy; the environment is slippery.
- TP3: the corrected simulator subtracts per-lane departures. The Q-table includes the light phase and groups queue sizes of 9 or more; this is a state approximation. The 100-step collection window is not a natural termination. A single training seed cannot establish superiority; compare independent training runs for statistical conclusions. Reward measures throughput, not waiting time or fairness.
- TP4: PPO is a genuine tabular clipped surrogate update; old action probabilities are frozen during each update. The value estimate is bootstrapped at truncation. There is no neural-network approximation, entropy bonus, or convergence guarantee. The 400-episode experiment demonstrates a limited mean-score improvement but Taxi is not solved.
- TP5 and TP6 are not present in the repository.
