"""Bit and block error counts of receivers on the test sets.

    python -m statefulnrx.evaluate --sets 1dmrs 2dmrs --out results/my_counts.npz

evaluates the checkpoints in ``checkpoints/``. A receiver is a checkpoint or one of the classical
references ``lmmse`` and ``genie-lmmse`` (see docs/evaluation.md).

The output has the errors of every slot (N sessions, L slots), so that any average can be computed
later: ``<set>/<receiver>/bit_errors`` and ``<set>/<receiver>/block_errors``, ``[N, L]``, with
``<set>/bits`` (data bits per slot, ``[N]``), ``<set>/snr_db`` ``[N, L]`` and ``<set>/speed_kmh``
``[N]``.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import torch

from .checkpoint import load_receiver
from .classical import ESTIMATORS, ClassicalReceiver
from .coding import block_errors
from .features import Features, make_features
from .metrics import ber, bler
from .models import DeepRx
from .simulation import SessionBatch
from .testsets import TestSet, match_test_sets

Receiver = Callable[[SessionBatch, Features], torch.Tensor]


@torch.no_grad()
def run_receiver(model: DeepRx, x: torch.Tensor, slots_per_call: int = 8) -> torch.Tensor:
    """LLRs of whole sessions, ``[B, L, C, S, K]`` to ``[B, L, q, S, K]``. The number of slots per
    call has no influence on the result: the state goes from one call to the next."""
    state, llrs = model.init_state(x.shape[0], x.device), []
    for slots in x.split(slots_per_call, dim=1):
        llr, state = model(slots, state)
        llrs.append(llr)
    return torch.cat(llrs, 1)


def neural_receiver(model: DeepRx) -> Receiver:
    return lambda batch, features: run_receiver(model, features.x)


def make_receiver(spec: str, device: str = "cuda:0") -> Receiver:
    """``spec``: "lmmse", "genie-lmmse" or the path of a checkpoint."""
    if spec in ESTIMATORS:
        return ClassicalReceiver(spec, device=device)
    return neural_receiver(load_receiver(spec, device))


def bit_errors(llr: torch.Tensor, features: Features) -> torch.Tensor:
    """Wrong bits of every slot after a hard decision, ``[B, L]``."""
    wrong = ((llr > 0) != (features.bits > 0.5)) & features.data_mask.unsqueeze(2)
    return wrong.sum(dim=(2, 3, 4)).to(torch.int32)


def evaluate(test_set: TestSet, receivers: Dict[str, Receiver], rate: Optional[float] = 0.9,
             num_sessions: Optional[int] = None, batch_size: int = 16,
             device: str = "cuda:0") -> Dict[str, np.ndarray]:
    """Counts of one test set, with the keys above. ``rate=None`` skips the channel decoding."""
    generator = test_set.generator(device)
    total = min(num_sessions or test_set.num_sessions, test_set.num_sessions)
    parts = defaultdict(list)
    for first in range(0, total, batch_size):
        batch = generator.batch(range(first, min(first + batch_size, total)))
        features = make_features(batch)
        q = features.bits.shape[2]
        parts["bits"].append((batch.data_mask[:, 0].sum(dim=(1, 2)) * q).to(torch.int32))
        parts["snr_db"].append(batch.snr_db)
        parts["speed_kmh"].append(torch.tensor([s["speed_kmh"] for s in batch.info]))
        for name, receiver in receivers.items():
            llr = receiver(batch, features)
            parts[f"{name}/bit_errors"].append(bit_errors(llr, features))
            if rate is not None:
                failed = block_errors(llr, features.bits, features.data_mask, rate)
                parts[f"{name}/block_errors"].append(failed)
    return {f"{test_set.name}/{k}": torch.cat(v).cpu().numpy() for k, v in parts.items()}


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Evaluate receivers; see docs/evaluation.md.")
    parser.add_argument("--sets", nargs="+", default=["2dmrs", "1dmrs"],
                        help="names or patterns, e.g. '1dmrs-snr*' (statefulnrx/testsets.py)")
    parser.add_argument("--receivers", nargs="+", default=None,
                        help="checkpoints, lmmse or genie-lmmse (default: checkpoints/*.pt)")
    parser.add_argument("--rate", type=float, default=0.9, help="code rate for the BLER")
    parser.add_argument("--no-bler", action="store_true", help="skip the channel decoding")
    parser.add_argument("--sessions", type=int, default=None,
                        help="use only the first sessions of every set")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=None, help=".npz file for the counts")
    args = parser.parse_args(argv)

    specs = args.receivers or [str(p) for p in sorted(Path("checkpoints").glob("*.pt"))]
    if not specs:
        parser.error("no checkpoints in checkpoints/; use --receivers")
    receivers = {s if s in ESTIMATORS else Path(s).stem: make_receiver(s, args.device)
                 for s in specs}
    counts: Dict[str, np.ndarray] = {}
    for test_set in match_test_sets(args.sets):
        start = time.time()
        counts.update(evaluate(test_set, receivers, None if args.no_bler else args.rate,
                               args.sessions, args.batch_size, args.device))
        print(f"{test_set.name}  ({len(counts[test_set.name + '/bits'])} sessions, "
              f"{time.time() - start:.0f} s)")
        for name in receivers:
            line = f"  {name:16s} BER {ber(counts, test_set.name, name):.3e}"
            if not args.no_bler:
                line += f"   BLER {bler(counts, test_set.name, name):.3e}"
            print(line, flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out, **counts)
    return counts


if __name__ == "__main__":
    main()
