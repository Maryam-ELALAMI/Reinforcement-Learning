"""Exercise the actual definitions in all four notebooks."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from env_traffic import TrafficEnvironment

ROOT = Path(__file__).resolve().parents[1]


def notebook_code(name):
    notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def functions_from(name):
    scope = {"np": np}
    for index, cell in enumerate(notebook_code(name)):
        tree = ast.parse(cell, filename=f"{name}:{index}")
        funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=funcs, type_ignores=[]), name, "exec"), scope)
    return scope


class OneStepEnv:
    """Tiny protocol double: stepping after termination/truncation is an error."""
    observation_space = SimpleNamespace(n=2)
    action_space = SimpleNamespace(n=2, seed=lambda *_: None, sample=lambda: 0)

    def __init__(self, terminated=False):
        self.terminated = terminated
        self.done = False

    def reset(self, seed=None):
        self.done = False
        return 0, {}

    def step(self, action):
        assert not self.done, "step after episode end"
        self.done = True
        return 1, 1.0, self.terminated, not self.terminated, {}


class NotebookAlgorithmsTests(unittest.TestCase):
    def test_notebooks_parse(self):
        for i in range(1, 5):
            for j, cell in enumerate(notebook_code(f"TP{i}.ipynb")):
                ast.parse(cell, filename=f"TP{i}:{j}")

    def test_cartpole_termination_and_truncation(self):
        run = functions_from("TP1.ipynb")["run_episode"]
        for terminated in (True, False):
            self.assertEqual(run(OneStepEnv(terminated), seed=42), (1, 1.0))

    def test_frozenlake_termination_and_epsilon_floor(self):
        f = functions_from("TP2.ipynb")
        for terminated in (True, False):
            env = OneStepEnv(terminated)
            table, scores, epsilon = f["train_q_learning"](env, episodes=5, decay=0.001)
            self.assertEqual(table.shape, (2, 2))
            self.assertEqual(epsilon, 0.01)
            np.testing.assert_array_equal(scores, np.ones(5))
            np.testing.assert_array_equal(f["evaluate"](env, range(5), table), np.ones(5))

    def test_q_learning_bootstraps_only_nonterminal_transitions(self):
        class TwoEpisodeEnv(OneStepEnv):
            def __init__(self, terminated):
                super().__init__(terminated)
                self.episode = -1

            def reset(self, seed=None):
                super().reset(seed)
                self.episode += 1
                return (1 if self.episode == 0 else 0), {}

        train = functions_from("TP2.ipynb")["train_q_learning"]
        for terminated, expected in ((True, 1.0), (False, 1.9)):
            table, _, _ = train(TwoEpisodeEnv(terminated), episodes=2, alpha=1.0,
                                gamma=0.9, epsilon=0, min_epsilon=0)
            self.assertAlmostEqual(table[0, 0], expected)

    def test_traffic_training_and_reproducibility(self):
        f = functions_from("TP3.ipynb")
        for name in ("train_q_learning", "train_sarsa"):
            with self.subTest(algorithm=name):
                table, rewards = f[name](TrafficEnvironment(), episodes=10)
                repeat, repeat_rewards = f[name](TrafficEnvironment(), episodes=10)
                self.assertEqual(table.shape, (10, 10, 10, 10, 2, 2))
                self.assertEqual(len(rewards), 10)
                self.assertTrue(np.isfinite(table).all())
                self.assertGreater(np.count_nonzero(table), 0)
                np.testing.assert_array_equal(table, repeat)
                np.testing.assert_array_equal(rewards, repeat_rewards)
                self.assertEqual(len(f["evaluate_policy"](TrafficEnvironment(), table, range(3))), 3)
        self.assertNotEqual(f["discretize_state"](np.ones(4), 0),
                            f["discretize_state"](np.ones(4), 1))

    def test_ppo_returns_and_advantages(self):
        f = functions_from("TP4.ipynb")
        returns = f["compute_discounted_rewards"]([1, 2, 3], 0.5)
        np.testing.assert_allclose(returns, [2.75, 3.5, 3.0])
        np.testing.assert_allclose(f["compute_discounted_rewards"]([1], 0.5, bootstrap=4), [3])
        np.testing.assert_allclose(f["compute_advantage"](returns, [0, 1, 2], np.array([1, 2, 0])),
                                   [1.75, 1.5, 3])

    def test_ppo_clipping_both_signs(self):
        f = functions_from("TP4.ipynb")
        logits = np.log([[.9, .1], [.1, .9]])
        objective, gradient = f["ppo_objective_and_gradient"](
            logits, np.array([0, 1]), np.array([0, 0]), np.array([.5, .5]), np.array([1., -1.]))
        self.assertAlmostEqual(objective, (1.2 - .8)/2)
        np.testing.assert_allclose(gradient, 0)

    def test_ppo_gradient_finite_difference(self):
        f = functions_from("TP4.ipynb")
        logits = np.array([[.1, -.1], [.0, .1]])
        args = (np.array([0, 1, 0]), np.array([0, 1, 1]), np.array([.5, .5, .5]), np.array([1., -2., .5]))
        _, gradient = f["ppo_objective_and_gradient"](logits, *args)
        numeric = np.zeros_like(logits)
        for index in np.ndindex(logits.shape):
            plus, minus = logits.copy(), logits.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numeric[index] = (f["ppo_objective_and_gradient"](plus, *args)[0] -
                              f["ppo_objective_and_gradient"](minus, *args)[0]) / 2e-6
        np.testing.assert_allclose(gradient, numeric, atol=1e-7)

    def test_ppo_update_probability_and_value(self):
        f = functions_from("TP4.ipynb")
        logits, values = np.zeros((2, 2)), np.zeros(2)
        old_probs = np.array([.5, .5])
        f["ppo_update"](logits, values, np.array([0, 1]), np.array([0, 0]), old_probs,
                        np.array([3., -2.]), np.array([3., -2.]), epochs=8)
        probs = f["softmax"](logits)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        self.assertTrue((probs > 0).all())
        self.assertGreater(probs[0, 0], .5)
        self.assertLess(probs[1, 0], .5)
        self.assertGreater(values[0], 0)
        self.assertLess(values[1], 0)
        np.testing.assert_array_equal(old_probs, [.5, .5])

    def test_ppo_collect_stops_at_both_end_conditions(self):
        f = functions_from("TP4.ipynb")
        for terminated in (True, False):
            result = f["collect_episode"](OneStepEnv(terminated), np.full((2, 2), .5), 42)
            self.assertEqual(len(result[2]), 1)
            self.assertEqual(result[-1], terminated)


if __name__ == "__main__":
    unittest.main()
