#!/usr/bin/env python3
"""autoDiep: a 10-tank diep.io-style battle royale.

    ./venv/bin/python main.py                   # you vs 9 bots (trained policy if one exists)
    ./venv/bin/python main.py --bots scripted   # you vs 9 hand-written bots
    ./venv/bin/python main.py --spectate        # watch 10 bots fight
    ./venv/bin/python main.py --checkpoint checkpoints/br_.../latest.pt

See game/game.py for controls.
"""

import argparse

from game.game import Game, ScriptedBots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bots", choices=["auto", "policy", "scripted"], default="auto")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--spectate", action="store_true")
    p.add_argument("--deterministic", action="store_true",
                   help="policy bots take their most likely action instead of sampling")
    args = p.parse_args()

    bots = ScriptedBots()
    if args.bots != "scripted":
        from rl.br_agent import PolicyBots, latest_br_checkpoint
        path = args.checkpoint or latest_br_checkpoint()
        if path:
            try:
                bots = PolicyBots(path, deterministic=args.deterministic)
                print(f"Policy bots from {path}")
            except RuntimeError:  # checkpoint from an older observation/action layout
                if args.bots == "policy":
                    raise
                print(f"{path} doesn't match the current game (trained before classes?); "
                      "using scripted bots")
        elif args.bots == "policy":
            raise SystemExit("No battle royale checkpoint found under checkpoints/br_*")
    Game(bots=bots, spectate=args.spectate).run()


if __name__ == "__main__":
    main()
