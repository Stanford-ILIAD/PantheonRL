"""Run with the optional Overcooked dependencies installed."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from overcookedgym.overcooked import OvercookedMultiEnv


def state(first, second):
    return SimpleNamespace(players=[SimpleNamespace(position=p) for p in (first, second)])


class ObservationTest(unittest.TestCase):
    def test_absolute_positions(self):
        with patch("overcookedgym.overcooked.OvercookedGridworld") as grid, \
             patch("overcookedgym.overcooked.MediumLevelPlanner"), \
             patch("overcookedgym.overcooked.OvercookedEnv") as backend:
            start = state((1, 2), (4, 5))
            after = state((2, 2), (4, 4))
            backend.return_value.state = start
            backend.return_value.step.return_value = (after, 2, False, {"shaped_r": 1})
            mdp = grid.from_layout_name.return_value
            mdp.get_standard_start_state.return_value = start

            def encode(s, planner):
                # The pinned encoder incorrectly repeats the first position.
                x, y = s.players[0].position
                return np.array([9., x, y]), np.array([8., x, y])

            mdp.featurize_state.side_effect = encode
            for ego in (0, 1):
                with self.subTest(ego=ego):
                    env = OvercookedMultiEnv("simple", ego_agent_idx=ego)
                    obs = env.multi_reset()
                    np.testing.assert_array_equal(obs[ego], [9, 1, 2])
                    np.testing.assert_array_equal(obs[1 - ego], [8, 4, 5])
                    obs, rewards, done, _ = env.multi_step(0, 1)
                    np.testing.assert_array_equal(obs[ego], [9, 2, 2])
                    np.testing.assert_array_equal(obs[1 - ego], [8, 4, 4])
                    self.assertEqual(rewards, (3, 3))
                    self.assertFalse(done)
