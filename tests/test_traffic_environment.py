import unittest
import numpy as np
from env_traffic import TrafficEnvironment


class TrafficEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = TrafficEnvironment(seed=42)

    def test_reset_returns_valid_state(self):
        state = self.env.reset(seed=42)
        self.assertEqual(state.shape, (4,))
        self.assertTrue(np.all((state >= 0) & (state <= 9)))
        self.assertEqual(self.env.current_light, 0)

    def test_keep_and_switch_light(self):
        for action, light in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            state, reward = self.env.step(action)
            self.assertEqual(self.env.current_light, light)
            self.assertTrue(np.all(state >= 0))
            self.assertTrue(0 <= reward <= 8)

    def test_conservation_in_each_green_lane(self):
        # Predict the exact random draws using a separate generator.
        for phase in (0, 1):
            with self.subTest(phase=phase):
                self.env.reset(seed=42)
                self.env.state[:] = [8, 7, 6, 5]
                self.env.current_light = phase
                before = self.env.state.copy()
                rng = np.random.default_rng(123)
                self.env.rng = np.random.default_rng(123)
                green = slice(0, 2) if phase == 0 else slice(2, 4)
                departures = np.minimum(before[green], rng.integers(1, 5, size=2))
                arrivals = rng.integers(0, 3, size=4)
                expected = before + arrivals
                expected[green] -= departures
                after, reward = self.env.step(0)
                np.testing.assert_array_equal(after, expected)
                self.assertEqual(reward, departures.sum())
                self.assertEqual(after.sum(), before.sum()+arrivals.sum()-reward)

    def test_observations_are_copies(self):
        state = self.env.reset(seed=42)
        state[:] = -1
        self.assertTrue(np.all(self.env.state >= 0))
        state, _ = self.env.step(0)
        state[:] = -1
        self.assertTrue(np.all(self.env.state >= 0))

    def test_reproducibility_and_invalid_action(self):
        other = TrafficEnvironment(seed=42)
        for action in (0, 1, 1, 0):
            state, reward = self.env.step(action)
            expected, expected_reward = other.step(action)
            np.testing.assert_array_equal(state, expected)
            self.assertEqual(reward, expected_reward)
        with self.assertRaises(ValueError):
            self.env.step(2)


if __name__ == "__main__":
    unittest.main()
