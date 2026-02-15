"""Default configuration for the multi-agent soccer environment.

These defaults match the dm_control soccer module's standard settings.
Override via command-line arguments in the scripts.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SoccerConfig:
    """Configuration for a multi-agent soccer environment.

    Attributes:
        team_size: Number of players per team (1-11). Total players = 2 * team_size.
        walker_type: Agent morphology. One of "BOXHEAD", "ANT", or "HUMANOID".
        time_limit: Episode duration in seconds.
        terminate_on_goal: If True, episode ends when a goal is scored (Task).
            If False, positions reset and play continues (MultiturnTask).
        disable_walker_contacts: If True, disable physical collisions between players.
            Useful for training stability in early stages.
        enable_field_box: If True, confine the ball within an invisible field boundary.
        keep_aspect_ratio: If True, maintain constant pitch proportions when scaling.
        random_seed: Random seed for reproducibility. None for random initialization.
    """

    team_size: int = 2
    walker_type: str = "BOXHEAD"
    time_limit: float = 45.0
    terminate_on_goal: bool = True
    disable_walker_contacts: bool = False
    enable_field_box: bool = False
    keep_aspect_ratio: bool = False
    random_seed: Optional[int] = None

    def validate(self) -> None:
        """Validate configuration values.

        Raises:
            ValueError: If any configuration value is invalid.
        """
        if not 1 <= self.team_size <= 11:
            raise ValueError(
                f"team_size must be between 1 and 11, got {self.team_size}"
            )

        valid_walker_types = {"BOXHEAD", "ANT", "HUMANOID"}
        if self.walker_type.upper() not in valid_walker_types:
            raise ValueError(
                f"walker_type must be one of {valid_walker_types}, "
                f"got '{self.walker_type}'"
            )

        if self.time_limit <= 0:
            raise ValueError(
                f"time_limit must be positive, got {self.time_limit}"
            )


def get_default_config() -> SoccerConfig:
    """Return a default soccer environment configuration."""
    return SoccerConfig()
