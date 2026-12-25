"""Smoke-test the original notebook functions without rewriting the notebooks."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
from env_traffic import TrafficEnvironment

ROOT = Path(__file__).resolve().parents[1]


def notebook_code(name):
    notebook = json.loads((ROOT / name).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def functions_from(name, names, **globals_):
    scope = {"np": np, **globals_}
    for index, cell in enumerate(notebook_code(name)):
        tree = ast.parse(cell, filename=f"{name}:{index}")
        funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        if funcs:
            exec(compile(ast.Module(body=funcs, type_ignores=[]), name, "exec"), scope)
    assert names <= scope.keys()
    return scope


class NotebookAlgorithmsTests(unittest.TestCase):
    def test_notebooks_parse(self):
        for name in ("TP1.ipynb", "TP2.ipynb", "TP3.ipynb", "TP4.ipynb"):
            with self.subTest(notebook=name):
                for index, cell in enumerate(notebook_code(name)):
                    ast.parse(cell, filename=f"{name}:{index}")

    def test_q_learning_and_sarsa(self):
        funcs = functions_from("TP3.ipynb", {"discretize_state", "train_q_learning", "train_sarsa"})
        for name in ("train_q_learning", "train_sarsa"):
            with self.subTest(algorithm=name):
                np.random.seed(42)
                table, rewards = funcs[name](TrafficEnvironment(), episodes=10)
                self.assertEqual(table.shape, (10, 10, 10, 10, 2))
                self.assertEqual(len(rewards), 10)
                self.assertTrue(np.isfinite(table).all())
                self.assertTrue(np.all(np.array(rewards) >= 0))
                self.assertGreater(np.count_nonzero(table), 0)

    def test_ppo_reward_and_advantage_helpers(self):
        funcs = functions_from("TP4.ipynb", {"compute_discounted_rewards", "compute_advantage"})
        rewards = funcs["compute_discounted_rewards"]([1, 2, 3], 0.5)
        np.testing.assert_allclose(rewards, [2.75, 3.5, 3.0])
        advantages = funcs["compute_advantage"](rewards, ["a", "b", "c"], {"a": 1, "b": 2})
        np.testing.assert_allclose(advantages, [1.75, 1.5, 3.0])


if __name__ == "__main__":
    unittest.main()
