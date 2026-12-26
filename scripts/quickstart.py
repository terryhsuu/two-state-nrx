"""Simulate a few uplink sessions and detect them with the trained receivers.

    python scripts/quickstart.py --dmrs 1 --speed 120 --snr 28.5

Runs on a GPU if there is one, otherwise on the CPU (about a minute).
"""
import argparse
import time

import torch

from statefulnrx import load_receiver
from statefulnrx.evaluate import bit_errors, run_receiver
from statefulnrx.features import make_features
from statefulnrx.simulation import ChannelConfig, PilotConfig, SessionGenerator, SimulationConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dmrs", type=int, default=1, choices=(1, 2), help="DMRS symbols per slot")
    parser.add_argument("--speed", type=float, default=120.0, help="UE speed [km/h]")
    parser.add_argument("--snr", type=float, default=28.5, help="SNR per resource element [dB]")
    parser.add_argument("--sessions", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="training seed of the receivers")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = SimulationConfig(
        channel=ChannelConfig(speed_grid_kmh=(args.speed,)), snr_db=(args.snr, args.snr),
        pilots=PilotConfig(num_dmrs_symbols=(args.dmrs,)), device=args.device)
    batch = SessionGenerator(config, split="quickstart").batch(range(args.sessions))
    features = make_features(batch)
    print(f"{args.sessions} sessions of 32 slots: {args.dmrs} DMRS symbol(s) per slot, "
          f"{args.speed:g} km/h, SNR {args.snr:g} dB")

    bits = float(features.data_mask[:, 0].sum()) * 6
    print(f"\n{'bit error rate':16s}{'slot 0':>10s}{'slots 1-7':>12s}{'slots 8-31':>12s}"
          f"{'all':>10s}")
    for name in ("deeprx", "statefulnrx"):
        receiver = load_receiver(f"checkpoints/{name}_s{args.seed}.pt", args.device)
        start = time.time()
        with torch.no_grad():
            errors = bit_errors(run_receiver(receiver, features.x), features).float().sum(0) / bits
        columns = [errors[0], errors[1:8].mean(), errors[8:].mean(), errors.mean()]
        print(f"{type(receiver).__name__:16s}" + "".join(
            f"{float(c):{w}.2e}" for c, w in zip(columns, (10, 12, 12, 10), strict=True))
            + f"   ({time.time() - start:.1f} s)")

    # What StatefulNRX knows about a slot before it sees it.
    with torch.no_grad():
        _, _, aux = receiver(features.x, return_aux=True)
    channel = features.channel[:, 1:]
    error = ((aux["prior"][:, 1:] - channel) ** 2).sum(dim=(0, 1, 2, 4))
    nmse = 10 * torch.log10(error / (channel ** 2).sum(dim=(0, 1, 2, 4)))
    print("\nerror of the predicted channel (NMSE, 0 dB: no information)\n  " + "  ".join(
        f"symbol {s}: {float(nmse[s]):.1f} dB" for s in (0, 4, 8, 13)))


if __name__ == "__main__":
    main()
