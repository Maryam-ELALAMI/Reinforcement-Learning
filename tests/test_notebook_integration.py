"""Execute every cell with real Gymnasium; required in GitHub Actions."""
import contextlib
import importlib.util
import io
import os
import unittest

from test_notebook_algorithms import notebook_code

HAS_GYM = importlib.util.find_spec("gymnasium") is not None


class NotebookIntegrationTests(unittest.TestCase):
    def test_dependencies_required_in_ci(self):
        if os.environ.get("RL_REQUIRE_GYM") == "1":
            self.assertTrue(HAS_GYM, "CI must install Gymnasium")

    @unittest.skipUnless(HAS_GYM, "Gymnasium not installed")
    def test_notebooks_end_to_end(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from unittest.mock import patch

        for i in range(1, 5):
            with self.subTest(notebook=i), contextlib.redirect_stdout(io.StringIO()), patch.object(plt, "show"):
                scope = {"__name__": "__main__"}
                try:
                    for j, cell in enumerate(notebook_code(f"TP{i}.ipynb")):
                        exec(compile(cell, f"TP{i}.ipynb:{j}", "exec"), scope)
                    if i == 1:
                        self.assertEqual(len(scope["series"]), 3)
                    elif i == 2:
                        self.assertEqual(len(scope["learned_scores"]), 100)
                        self.assertEqual(scope["q_table"].shape, (16, 4))
                        self.assertTrue(np.isfinite(scope["q_table"]).all())
                    elif i == 3:
                        self.assertEqual(len(scope["q_eval"]), 100)
                    elif i == 4:
                        self.assertEqual(len(scope["scores_before"]), 20)
                        self.assertEqual(len(scope["scores_after"]), 20)
                        np.testing.assert_allclose(scope["policy_table"].sum(axis=1), 1)
                finally:
                    plt.close("all")
