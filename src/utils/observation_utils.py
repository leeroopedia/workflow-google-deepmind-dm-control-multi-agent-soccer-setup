"""Utilities for inspecting observation and action spaces.

Provides formatted printing of environment specs and sample observations
to help users understand the multi-agent observation structure.
"""

import logging
from typing import Dict, List

import dm_env
import numpy as np

logger = logging.getLogger(__name__)


def print_action_spec(action_specs: List[dm_env.specs.BoundedArray]) -> None:
    """Print action specifications for all players.

    Args:
        action_specs: List of BoundedArray specs, one per player.
    """
    print(f"\n{'='*60}")
    print(f"ACTION SPECIFICATIONS ({len(action_specs)} players)")
    print(f"{'='*60}")

    for i, spec in enumerate(action_specs):
        team = "Home" if i < len(action_specs) // 2 else "Away"
        player_idx = i if i < len(action_specs) // 2 else i - len(action_specs) // 2
        print(f"\n  Player {i} ({team} #{player_idx}):")
        print(f"    Shape:   {spec.shape}")
        print(f"    Dtype:   {spec.dtype}")
        print(f"    Minimum: {spec.minimum}")
        print(f"    Maximum: {spec.maximum}")


def print_observation_spec(
    observation_specs: List[Dict[str, dm_env.specs.Array]],
) -> None:
    """Print observation specifications for all players.

    Args:
        observation_specs: List of observation spec dicts, one per player.
    """
    print(f"\n{'='*60}")
    print(f"OBSERVATION SPECIFICATIONS ({len(observation_specs)} players)")
    print(f"{'='*60}")

    for i, obs_spec in enumerate(observation_specs):
        team = "Home" if i < len(observation_specs) // 2 else "Away"
        player_idx = (
            i if i < len(observation_specs) // 2
            else i - len(observation_specs) // 2
        )
        print(f"\n  Player {i} ({team} #{player_idx}): {len(obs_spec)} observations")
        print(f"  {'Name':<45} {'Shape':<15} {'Dtype':<10}")
        print(f"  {'-'*45} {'-'*15} {'-'*10}")

        for name, spec in sorted(obs_spec.items()):
            print(f"  {name:<45} {str(spec.shape):<15} {str(spec.dtype):<10}")


def print_sample_observation(
    observations: List[Dict[str, np.ndarray]],
    player_index: int = 0,
) -> None:
    """Print a sample observation for a single player.

    Args:
        observations: List of observation dicts from a timestep.
        player_index: Which player's observation to display.
    """
    if player_index >= len(observations):
        print(f"Player index {player_index} out of range (max {len(observations) - 1})")
        return

    obs = observations[player_index]
    team = "Home" if player_index < len(observations) // 2 else "Away"
    player_idx = (
        player_index if player_index < len(observations) // 2
        else player_index - len(observations) // 2
    )

    print(f"\n{'='*60}")
    print(f"SAMPLE OBSERVATION - Player {player_index} ({team} #{player_idx})")
    print(f"{'='*60}")

    for name in sorted(obs.keys()):
        value = obs[name]
        print(f"\n  {name}:")
        print(f"    Shape: {value.shape}, Dtype: {value.dtype}")
        if value.size <= 10:
            print(f"    Value: {value}")
        else:
            print(f"    Value (first 5): {value.flat[:5]}")
            print(f"    Value (last 5):  {value.flat[-5:]}")
