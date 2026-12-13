"""Compare three decisions on the same synthetic short straddle, entirely on CPU."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments" / "v3"))
import engine
import market
import solver


@torch.no_grad()
def demo(seed):
    torch.set_num_threads(1)
    tape = market.generate(64, seed, "cpu")
    const, state, rows, sizes, _ = engine.pack(tape)
    # Select by opening conditions only. Seed 123 gives ten short MO pairs.
    eligible = (const["side"] < 0) & (const["kind"] == 0) & (const["groups"] >= 2)
    if not eligible.any():
        raise SystemExit("No funded short straddle with two or more pairs. Try --seed 123.")
    i = int(eligible.nonzero()[0, 0])
    lane = slice(i, i + 1)
    s = {k: v[lane] for k, v in engine.unpack(rows[0], sizes, const).items()}
    initial = state[lane]
    q, cash = initial[:, :6], initial[:, 6]
    targets, mask, _ = engine.menu(s, q, cash)
    controls = q.new_tensor([[0, 0, 0, 0, 0, -0.75]])
    joint = solver.joint(s, q, controls)
    action = 8 if mask[0, 8] else 0

    print("V3 | One simulated decision | Illustrative actions, no trained weights")
    print(
        f"Seed {seed}, lane {i} | {market.PRODUCTS[int(s['product'])]} short straddle "
        f"| spot {s['spot'].item():.4f} | strike {s['strike'][0, 0].item():g}"
    )
    print(f"Initial capital CNY {s['capital'].item():,.0f} | {int(s['groups'])} pairs")
    print(f"J: continue, controls {controls[0].tolist()} (neutral Greek targets)")
    print(f"H: {int(mask.sum())}/16 legal choices, ID {action} ({engine.MENU[action]})")
    print("Signed lots: core C/P, wing C/P, next-expiry C/P. Cost excludes opening.")
    print(f"{'Choice':<9}{'Holdings after 1 s':<31}{'Result':<12}{'Cost (CNY)':>12}")

    # Each alternative starts from the same funded account and sees the same fill quote.
    live = s["valid"].bool()
    exiting = torch.zeros_like(live)
    for key, target in (("hold", q), ("j", joint), ("h", targets[:, action])):
        after, evidence = engine.execution(s, initial, live, target, exiting, key)
        post = evidence[:, :6]
        cost = engine.cost(s, post - q, "fill_").sum().item()
        status = "filled" if (post != q).any() else "held"
        if after[0, 10] > initial[0, 10]:
            status = "rejected"
        print(f"{key.upper():<9}{str(post[0].int().tolist()):<31}{status:<12}{cost:>12,.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=123, help="Synthetic market seed")
    demo(parser.parse_args().seed)
