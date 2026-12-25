import unittest
import numpy as np
from env_traffic import TrafficEnvironment


class TrafficEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = TrafficEnvironment()

    def test_reset_returns_valid_state(self):
        state = self.env.reset()
        self.assertEqual(state.shape, (4,))
        self.assertTrue(np.all(state >= 0))
        self.assertEqual(self.env.current_light, 0)

    def test_keep_light(self):
        self.env.reset()
        state, reward = self.env.step(0)
        self.assertEqual(self.env.current_light, 0)
        self.assertTrue(np.all(state >= 0))
        self.assertGreaterEqual(reward, 0)

    def test_switch_light(self):
        self.env.reset()
        self.env.step(1)
        self.assertEqual(self.env.current_light, 1)
        self.env.step(1)
        self.assertEqual(self.env.current_light, 0)


if __name__ == '__main__':
    unittest.main()
