"""Parameters, multiply-accumulate operations (MACs), size of the state and, on request, run time.

    python scripts/complexity.py [--latency]

MACs are counted per slot of one user, in the convolutions and linear layers.
"""
import argparse
import time
from collections import Counter

import torch
import torch.nn as nn

from statefulnrx import DeepRx, StatefulNRX
from statefulnrx.features import num_input_channels


def count_macs(model: nn.Module, x: torch.Tensor) -> int:
    total = Counter()

    def hook(module, inputs, output):
        positions = output[0, 0].numel() if isinstance(module, nn.Conv2d) else 1
        total["macs"] += module.weight.numel() * positions

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(x)
    for h in hooks:
        h.remove()
    return total["macs"]


@torch.no_grad()
def latency_ms(model: nn.Module, users: int, device: str, repetitions: int = 100) -> float:
    """Median time of one slot for ``users`` users at once."""
    model = model.to(device).eval()
    x = torch.randn(users, 1, num_input_channels(4, 6), 14, 144, device=device)
    _, state = model(x)
    times = []
    for _ in range(repetitions + 10):                     # the first 10 are for warming up
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(x, state)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * float(torch.tensor(times[10:]).median())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--latency", action="store_true", help="also measure the run time (GPU)")
    args = parser.parse_args()
    x = torch.randn(1, 1, num_input_channels(4, 6), 14, 144)
    macs = {}
    print(f"{'':14s}{'parameters':>12s}{'GMAC per slot':>15s}{'state (numbers per user)':>27s}")
    for model in (DeepRx(), StatefulNRX()):
        name, state = type(model).__name__, model.init_state(1)
        parameters = sum(p.numel() for p in model.parameters())
        numbers = sum(v.numel() for v in vars(state).values()) if state else 0
        macs[name] = count_macs(model, x)
        print(f"{name:14s}{parameters:12,d}{macs[name] / 1e9:15.3f}{numbers:27,d}")
        if args.latency:
            print("  " + "   ".join(
                f"{n} user{'s' * (n > 1)}: {latency_ms(model, n, 'cuda:0'):.1f} ms per slot"
                for n in (1, 16)))
    print(f"extra MACs of StatefulNRX: {100 * (macs['StatefulNRX'] / macs['DeepRx'] - 1):.2f} %")


if __name__ == "__main__":
    main()
