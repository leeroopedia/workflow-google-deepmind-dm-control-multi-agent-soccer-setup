#!/usr/bin/env python3
"""Run multi-agent soccer episodes with random agents.

Builds a dm_control soccer environment with the specified configuration
and runs episodes using random baseline agents.

Usage:
    python scripts/run_soccer.py
    python scripts/run_soccer.py --team-size 1 --walker-type ANT
    python scripts/run_soccer.py --num-episodes 5 --no-terminate-on-goal
    python scripts/run_soccer.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.default import SoccerConfig
from src.agents.random_agent import create_random_agents
from src.environment.builder import build_soccer_environment
from src.environment.wrappers import EpisodeLogger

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
        "--time-limit",
        type=float,
        default=45.0,
        help="Episode time limit in seconds. Default: 45.0",
    )
    parser.add_argument(
        "--no-terminate-on-goal",
        action="store_true",
        help="Continue play after goals instead of ending the episode.",
    )
    parser.add_argument(
        "--disable-walker-contacts",
        action="store_true",
        help="Disable physical collisions between players.",
    )
    parser.add_argument(
        "--enable-field-box",
        action="store_true",
        help="Confine the ball within the pitch boundaries.",
    )
    parser.add_argument(
        "--keep-aspect-ratio",
        action="store_true",
        help="Maintain constant pitch proportions when scaling.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=3,
        help="Number of episodes to run. Default: 3",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def run_episode(env, agents, episode_logger):
    """Run a single episode.

    Args:
        env: The soccer environment.
        agents: List of agents, one per player.
        episode_logger: Episode statistics tracker.

    Returns:
        Number of steps taken in the episode.
    """
    timestep = env.reset()
    episode_logger.on_reset(timestep)

    step_count = 0
    while not timestep.last():
        # Collect actions from all agents
        actions = [
            agent.step(obs)
            for agent, obs in zip(agents, timestep.observation)
        ]

        # Step the environment with all actions
        timestep = env.step(actions)
        episode_logger.on_step(timestep)
        step_count += 1

    episode_logger.on_episode_end()
    return step_count


def main() -> None:
    """Main entry point for running soccer episodes."""
    args = parse_args()

    # Build configuration from arguments
    config = SoccerConfig(
        team_size=args.team_size,
        walker_type=args.walker_type,
        time_limit=args.time_limit,
        terminate_on_goal=not args.no_terminate_on_goal,
        disable_walker_contacts=args.disable_walker_contacts,
        enable_field_box=args.enable_field_box,
        keep_aspect_ratio=args.keep_aspect_ratio,
        random_seed=args.seed,
    )

    logger.info("Starting multi-agent soccer with %dv%d %s",
                config.team_size, config.team_size, config.walker_type)

    # Step 1-3: Build the environment
    env = build_soccer_environment(config)

    # Create random agents for all players
    action_specs = env.action_spec()
    num_players = len(action_specs)
    agents = create_random_agents(action_specs, seed=args.seed)

    logger.info("Created %d random agents", num_players)

    # Step 5: Run episodes
    episode_logger = EpisodeLogger(num_players=num_players)

    for episode_idx in range(args.num_episodes):
        logger.info("--- Episode %d/%d ---", episode_idx + 1, args.num_episodes)
        steps = run_episode(env, agents, episode_logger)
        logger.info("Episode %d finished in %d steps", episode_idx + 1, steps)

    # Print summary
    print(f"\n{episode_logger.summary()}")

    env.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
