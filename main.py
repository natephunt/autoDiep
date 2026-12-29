#!/usr/bin/env python3
"""autoDiep: a 10-tank diep.io-style battle royale.

    ./venv/bin/python main.py                   # you vs 9 bots (trained policy if one exists)
    ./venv/bin/python main.py --bots scripted   # you vs 9 hand-written bots
    ./venv/bin/python main.py --spectate        # watch 10 bots fight
    ./venv/bin/python main.py --checkpoint checkpoints/br_.../latest.pt
    ./venv/bin/python main.py --ffa             # free-for-all: no zone, respawns
    ./venv/bin/python main.py --ffa --bot-class triplet   # bots all play one class path
    ./venv/bin/python main.py --no-classes --checkpoint checkpoints/br_2026-11-23_11-31-05/latest.pt

See game/game.py for controls.
"""

import argparse
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bots", choices=["auto", "policy", "scripted", "transformer"], default="auto")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--spectate", action="store_true")
    p.add_argument("--record", nargs="?", const="manual", choices=["manual", "auto"],
                   help="save your own play as training data for the transformer (rlTransformer/). "
                        "auto: your stats and classes are picked for you, same as the transformer bot's")
    p.add_argument("--deterministic", action="store_true",
                   help="policy bots take their most likely action instead of sampling")
    p.add_argument("--ffa", action="store_true",
                   help="free-for-all: no zone, bigger map, respawns (bots: checkpoints/best_ffa.pt "
                        "if it exists, else the battle royale best)")
    p.add_argument("--bot-class", default=None, metavar="TAG",
                   help="FFA: bots are a class specialist, checkpoints/best_ffa_<TAG>.pt "
                        "(triplet, ranger, streamliner, annihilator - whichever are trained)")
    p.add_argument("--rules", choices=["v1", "v2"], default=None,
                   help="battle royale rules: v1 (flat zone damage, survivors share the win at the "
                        "time cap) or v2 (zone does 6%% max hp/s, survivors ranked by health). "
                        "Default: v2 if checkpoints/best_v2.pt exists, else v1")
    p.add_argument("--no-classes", action="store_true",
                   help="everyone stays Basic (for checkpoints trained before classes, e.g. run 3)")
    args = p.parse_args()
    if args.record and args.spectate:
        p.error("--record needs you to play, so it can't be combined with --spectate")
    if args.no_classes:
        os.environ["AUTODIEP_NO_CLASSES"] = "1"   # read by game/settings.py at import
    if args.ffa:
        os.environ["AUTODIEP_MODE"] = "ffa"
    rules = args.rules or ("v2" if os.path.isfile("checkpoints/best_v2.pt") else "v1")
    os.environ["AUTODIEP_BR_RULES"] = rules
    from game.game import Game, ScriptedBots

    bots = ScriptedBots()
    if args.bots == "transformer":
        from rlTransformer.agent import TransformerBots
        from rlTransformer.model import CHECKPOINT
        path = args.checkpoint or CHECKPOINT
        if not os.path.isfile(path):
            raise SystemExit(f"{path} doesn't exist yet (train it with rlTransformer.train)")
        bots = TransformerBots(path, deterministic=args.deterministic)
        print(f"Transformer bots from {path}")
    elif args.bots != "scripted":
        from rl.br_agent import PolicyBots, latest_br_checkpoint
        path = args.checkpoint or latest_br_checkpoint()
        if args.bot_class:
            path = os.path.join("checkpoints", f"best_ffa_{args.bot_class}.pt")
            if not os.path.isfile(path):
                raise SystemExit(f"{path} doesn't exist yet (no {args.bot_class} specialist trained)")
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
    recorder = None
    if args.record:
        from rlTransformer.data import Recorder
        recorder = Recorder(auto_build=args.record == "auto")
    Game(bots=bots, spectate=args.spectate, recorder=recorder).run()


if __name__ == "__main__":
    main()
