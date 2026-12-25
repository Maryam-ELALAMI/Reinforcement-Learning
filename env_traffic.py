"""Four-lane stochastic traffic simulator used in TP3."""
import numpy as np


class TrafficEnvironment:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def step(self, action):
        if action not in (0, 1):
            raise ValueError("action must be 0 (keep) or 1 (switch)")
        if action == 1:
            self.current_light = 1 - self.current_light

        green = slice(0, 2) if self.current_light == 0 else slice(2, 4)
        # Subtract only the vehicles that passed from each individual lane.
        passed = np.minimum(self.state[green], self.rng.integers(1, 5, size=2))
        self.state[green] -= passed
        arrivals = self.rng.integers(0, 3, size=4)
        self.state += arrivals
        return self.state.copy(), int(passed.sum())

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.integers(0, 10, size=4)
        self.current_light = 0
        return self.state.copy()


if __name__ == "__main__":
    env = TrafficEnvironment(seed=42)
    print("Initial state:", env.reset(seed=42))
    for _ in range(10):
        action = int(env.rng.integers(2))
        state, reward = env.step(action)
        print(f"Action: {action}, light: {env.current_light}, queues: {state}, passed: {reward}")
