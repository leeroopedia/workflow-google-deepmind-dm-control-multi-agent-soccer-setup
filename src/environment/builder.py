"""Build multi-agent soccer environments using dm_control.

This module provides the core environment construction logic, mapping
configuration parameters to dm_control's soccer.load() factory.
"""

import logging
from typing import Optional

from dm_control.locomotion import soccer

from config.default import SoccerConfig

logger = logging.getLogger(__name__)

# Map string walker type names to dm_control enum values
_WALKER_TYPE_MAP = {
    "BOXHEAD": soccer.WalkerType.BOXHEAD,
    "ANT": soccer.WalkerType.ANT,
    "HUMANOID": soccer.WalkerType.HUMANOID,
}


def build_soccer_environment(config: SoccerConfig):
    """Build a multi-agent soccer environment from configuration.

    Args:
        config: Soccer environment configuration specifying team size,
            walker type, game rules, and other parameters.

    Returns:
        A dm_control composer.Environment with multi-agent support.
        The environment's reset() returns a TimeStep with per-player
        observations, and step() accepts a list of per-player actions.

    Raises:
        ValueError: If the configuration is invalid.
        KeyError: If the walker type is not recognized.

    Example:
        >>> from config.default import SoccerConfig
        >>> config = SoccerConfig(team_size=2, walker_type="BOXHEAD")
        >>> env = build_soccer_environment(config)
        >>> timestep = env.reset()
        >>> print(len(timestep.observation))  # 4 players (2v2)
        4
    """
    config.validate()

    walker_type = _WALKER_TYPE_MAP[config.walker_type.upper()]
    total_players = config.team_size * 2

    logger.info(
        "Building soccer environment: %dv%d with %s walkers",
        config.team_size,
        config.team_size,
        config.walker_type,
    )
    logger.info(
        "Game rules: time_limit=%.1fs, terminate_on_goal=%s, "
        "walker_contacts=%s, field_box=%s",
        config.time_limit,
        config.terminate_on_goal,
        not config.disable_walker_contacts,
        config.enable_field_box,
    )

    env = soccer.load(
        team_size=config.team_size,
        time_limit=config.time_limit,
        random_state=config.random_seed,
        disable_walker_contacts=config.disable_walker_contacts,
        enable_field_box=config.enable_field_box,
        keep_aspect_ratio=config.keep_aspect_ratio,
        terminate_on_goal=config.terminate_on_goal,
        walker_type=walker_type,
    )

    logger.info(
        "Environment created with %d players. "
        "Action specs: %d per-player specs, Observation specs: %d per-player specs",
        total_players,
        len(env.action_spec()),
        len(env.observation_spec()),
    )

    return env
