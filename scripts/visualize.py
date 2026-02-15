#!/usr/bin/env python3
"""Launch an interactive viewer for the multi-agent soccer environment.

Opens the dm_control viewer with a configured soccer environment.
Requires a display server (or MUJOCO_GL=glfw).

Usage:
    python scripts/visualize.py
    python scripts/visualize.py --team-size 3 --walker-type HUMANOID
    python scripts/visualize.py --help

Controls (in viewer):
    - Space: Pause/resume
    - Backspace: Reset episode
    - Mouse drag: Rotate camera
    - Scroll: Zoom
    - Double-click: Select body
    - Ctrl+click: Apply force to body
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dm_control import viewer
from dm_control.locomotion import soccer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_WALKER_TYPE_MAP = {
    "BOXHEAD": soccer.WalkerType.BOXHEAD,
    "ANT": soccer.WalkerType.ANT,
    "HUMANOID": soccer.WalkerType.HUMANOID,
}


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
        help="Continue play after goals.",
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
    return parser.parse_args()


def main() -> None:
    """Main entry point for visualization."""
    args = parse_args()

    walker_type = _WALKER_TYPE_MAP[args.walker_type]

    logger.info(
        "Launching viewer: %dv%d with %s walkers",
        args.team_size, args.team_size, args.walker_type,
    )

    def environment_loader():
        """Factory function for the viewer to create/recreate the environment."""
        return soccer.load(
            team_size=args.team_size,
            time_limit=args.time_limit,
            disable_walker_contacts=args.disable_walker_contacts,
            enable_field_box=args.enable_field_box,
            terminate_on_goal=not args.no_terminate_on_goal,
            walker_type=walker_type,
        )

    viewer.launch(environment_loader)


if __name__ == "__main__":
    main()
