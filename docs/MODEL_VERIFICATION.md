# Reinforcement learning verification

The notebook smoke tests run the original function definitions from TP3 and TP4 without changing the notebooks. They parse all four notebooks, train the original Q-Learning and SARSA functions for 10 episodes each with a fixed NumPy seed, and verify finite/nonzero Q-tables, reward arrays and PPO-related reward/advantage helpers.

```bash
python -m pip install numpy
python -m unittest discover -s tests -v
```

This is a reproducibility smoke test, not a full benchmark. The training environment contains a known vehicle-accounting issue (aggregate throughput is subtracted from each green lane). TP1/TP2 contain loops that do not consistently handle Gymnasium's truncation. The TP4 policy update computes a ratio from the same value rather than distinct current/old policy probabilities; its tabular probabilities are not normalized. It is therefore a pedagogical approximation, not a verified PPO agent. The tests do not assert convergence or algorithm superiority. None of these business-logic issues has been changed.

No saved trained model weights are tracked in this repository. Full notebook execution requires the additional dependencies and a compatible rendering environment.
