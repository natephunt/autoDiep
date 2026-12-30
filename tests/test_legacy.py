"""./venv/bin/python -m tests.test_legacy: the converted stage 4 bots play as the originals did."""

import torch

from legacy.film import OLD_POLICIES, convert


def test_conversion_changes_nothing():
    from rl.br_env import LAYOUT, Layout
    from rl.br_policy import policy_from_state_dict
    five = Layout(True, 5)
    for name, (source, *_) in OLD_POLICIES.items():
        old = torch.load(f"checkpoints/{source}", map_location="cpu", weights_only=False)["model"]
        new = policy_from_state_dict(torch.load(convert(name), map_location="cpu")["model"])
        # The same made-up situation in both layouts; the inputs the old bot never had are random.
        x, was = torch.randn(16, LAYOUT.dim), []
        for (block, _, n), (_, at, width) in zip(five.class_blocks(), LAYOUT.class_blocks()):
            if block.endswith("_class"):
                x[:, at:at + width] = torch.eye(width)[torch.randint(5, (16,))]
            if old["trunk.0.weight"].shape[1] == five.dim or not block.endswith("_weapon"):
                was.append(x[:, at:at + n])
        was = torch.cat(was, 1)
        now = torch.tanh(new.trunk[0](x))
        then = torch.tanh(was @ old["trunk.0.weight"].T + old["trunk.0.bias"])
        assert torch.allclose(now, then, atol=1e-5), name
        if "x_w2" in old:
            assert torch.equal(new.x_w2[:5], old["x_w2"]) and torch.equal(new.x_wh[:5], old["x_wh"])


if __name__ == "__main__":
    test_conversion_changes_nothing()
    print("ok test_conversion_changes_nothing")
