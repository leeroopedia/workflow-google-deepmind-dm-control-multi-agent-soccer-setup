"""Environment wrappers for logging and monitoring soccer episodes."""

import logging
from typing import List, Optional

import dm_env
import numpy as np

logger = logging.getLogger(__name__)


class EpisodeLogger:
    """Tracks per-episode statistics for a multi-agent soccer environment.

    This is not a dm_env wrapper but a standalone tracker that processes
    timesteps returned by the environment.

    Attributes:
        num_players: Total number of players in the environment.
        episode_count: Number of completed episodes.
        episode_rewards: Cumulative rewards for the current episode per player.
        episode_steps: Number of steps in the current episode.

    Example:
        >>> tracker = EpisodeLogger(num_players=4)
        >>> timestep = env.reset()
        >>> tracker.on_reset(timestep)
        >>> while not timestep.last():
        ...     timestep = env.step(actions)
        ...     tracker.on_step(timestep)
        >>> tracker.on_episode_end()
    """

    def __init__(self, num_players: int) -> None:
        """Initialize the episode logger.

        Args:
            num_players: Total number of players in the environment.
        """
        self.num_players = num_players
        self.episode_count = 0
        self.episode_rewards: np.ndarray = np.zeros(num_players)
        self.episode_steps = 0
        self._total_goals_home = 0
        self._total_goals_away = 0

    def on_reset(self, timestep: dm_env.TimeStep) -> None:
        """Handle environment reset.

        Args:
            timestep: The initial timestep from env.reset().
        """
        self.episode_rewards = np.zeros(self.num_players)
        self.episode_steps = 0

    def on_step(self, timestep: dm_env.TimeStep) -> None:
        """Handle an environment step.

        Args:
            timestep: The timestep returned from env.step().
        """
        self.episode_steps += 1
        if timestep.reward is not None:
            rewards = np.array(timestep.reward)
            self.episode_rewards += rewards

            # Detect goals: home player reward of +1 means home scored
            if len(rewards) > 0:
                home_team_size = self.num_players // 2
                if rewards[0] > 0.5:
                    self._total_goals_home += 1
                    logger.info(
                        "GOAL! Home team scores (step %d)", self.episode_steps
                    )
                elif rewards[0] < -0.5:
                    self._total_goals_away += 1
                    logger.info(
                        "GOAL! Away team scores (step %d)", self.episode_steps
                    )

    def on_episode_end(self) -> None:
        """Handle episode completion. Logs summary statistics."""
        self.episode_count += 1
        home_team_size = self.num_players // 2
        home_reward = self.episode_rewards[:home_team_size].sum()
        away_reward = self.episode_rewards[home_team_size:].sum()

        logger.info(
            "Episode %d completed: %d steps, "
            "home_reward=%.1f, away_reward=%.1f",
            self.episode_count,
            self.episode_steps,
            home_reward,
            away_reward,
        )

    def summary(self) -> str:
        """Return a summary string of all episodes played.

        Returns:
            A formatted string summarizing episodes, goals, and rewards.
        """
        return (
            f"Soccer Session Summary:\n"
            f"  Episodes played: {self.episode_count}\n"
            f"  Total goals - Home: {self._total_goals_home}, "
            f"Away: {self._total_goals_away}"
        )
