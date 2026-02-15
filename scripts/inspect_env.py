#!/usr/bin/env python3
"""Inspect the multi-agent soccer environment's observation and action spaces.

Builds the environment and prints detailed information about per-player
action specs, observation specs, and a sample observation.

Usage:
    python scripts/inspect_env.py
    python scripts/inspect_env.py --team-size 3 --walker-type HUMANOID
    python scripts/inspect_env.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.default import SoccerConfig
from src.environment.builder import build_soccer_environment
from src.utils.observation_utils import (
    print_action_spec,
    print_observation_spec,
    print_sample_observation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--team-size",
        type=int,
        default=2,
        help="Number of players per team (1-11). Default: 2",
    )
    parser.add_argument(
        "--walker-type",
        type=str,
        default="BOXHEAD",
        choices=["BOXHEAD", "ANT", "HUMANOID"],
        help="Walker morphology. Default: BOXHEAD",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )
    parser.add_argument(
        "--player-index",
        type=int,
        default=0,
        help="Player index for sample observation. Default: 0",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point for environment inspection."""
    args = parse_args()

    config = SoccerConfig(
        team_size=args.team_size,
        walker_type=args.walker_type,
        random_seed=args.seed,
    )

    logger.info(
        "Inspecting %dv%d soccer environment with %s walkers",
        config.team_size, config.team_size, config.walker_type,
    )

    # Build the environment
    env = build_soccer_environment(config)

    # Print environment summary
    num_players = config.team_size * 2
    print(f"\n{'='*60}")
    print(f"ENVIRONMENT SUMMARY")
    print(f"{'='*60}")
    print(f"  Team size:     {config.team_size}v{config.team_size}")
    print(f"  Total players: {num_players}")
    print(f"  Walker type:   {config.walker_type}")
    print(f"  Time limit:    {config.time_limit}s")

    # Step 4: Print action and observation specs
    action_specs = env.action_spec()
    observation_specs = env.observation_spec()

    print_action_spec(action_specs)
    print_observation_spec(observation_specs)

    # Reset and print a sample observation
    logger.info("Resetting environment to get sample observation...")
    timestep = env.reset()

    print_sample_observation(
        timestep.observation,
        player_index=args.player_index,
    )

    env.close()
    logger.info("Inspection complete.")


if __name__ == "__main__":
    main()
