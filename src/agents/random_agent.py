"""Random baseline agent for multi-agent soccer.

Provides a simple agent that samples uniformly from the action space.
Useful as a baseline or for testing environment functionality.
"""

import logging
from typing import List

import dm_env
import numpy as np

logger = logging.getLogger(__name__)


class RandomAgent:
    """Agent that takes uniformly random actions within the action spec bounds.

    This serves as a baseline policy and as a test harness for verifying
    that the environment is correctly configured.

    Args:
        action_spec: A dm_env BoundedArray spec defining the action space
            for a single player.
        seed: Optional random seed for reproducibility.

    Example:
        >>> spec = env.action_spec()[0]
        >>> agent = RandomAgent(action_spec=spec, seed=42)
        >>> observation = timestep.observation[0]
        >>> action = agent.step(observation)
    """

    def __init__(self, action_spec: dm_env.specs.BoundedArray, seed: int = None) -> None:
        self._action_spec = action_spec
        self._rng = np.random.RandomState(seed)

    def step(self, observation: dict) -> np.ndarray:
        """Select a random action.

        Args:
            observation: The player's observation dict (unused by random agent).

        Returns:
            A numpy array of actions sampled uniformly within the action spec bounds.
        """
        return self._rng.uniform(
            low=self._action_spec.minimum,
            high=self._action_spec.maximum,
            size=self._action_spec.shape,
        ).astype(self._action_spec.dtype)


def create_random_agents(
    action_specs: List[dm_env.specs.BoundedArray],
    seed: int = None,
) -> List[RandomAgent]:
    """Create a list of random agents, one per player.

    Args:
        action_specs: List of action specs, one per player.
        seed: Base random seed. Each agent gets seed + player_index.

    Returns:
        List of RandomAgent instances, one per player.
    """
    agents = []
    for i, spec in enumerate(action_specs):
        agent_seed = (seed + i) if seed is not None else None
        agents.append(RandomAgent(action_spec=spec, seed=agent_seed))
    return agents
