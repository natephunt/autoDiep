"""One bot from two: plays as BASE until AT tanks are left, then as CLOSER.

    ./venv/bin/python -m rlTransformer.combine BASE CLOSER OUT [AT]
"""

import sys

import torch

base, closer = (torch.load(p, map_location="cpu") for p in sys.argv[1:3])
if base["config"] != closer["config"]:
    sys.exit("The two networks must have the same size and memory")
torch.save({"target_net": base["target_net"], "config": base["config"], "closer": closer["target_net"],
            "close_at": int(sys.argv[4]) if len(sys.argv) > 4 else 2}, sys.argv[3])
