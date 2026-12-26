"""Training.

The receivers are trained in stages, each starting from the weights of an earlier one:

    deeprx-16qam -> deeprx-16qam-2 -> deeprx-64qam -> statefulnrx
                                                   -> deeprx         (the reference)

    python -m statefulnrx.train statefulnrx --seed 0 --dir runs/seed0

reads ``runs/seed0/deeprx-64qam.pt`` and writes ``runs/seed0/statefulnrx.pt`` and ``.jsonl`` (the
log). ``scripts/train_all.sh`` runs all stages of one seed. See docs/training.md.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional

import torch
import torch.nn.functional as F

from .checkpoint import MODELS, load_receiver, save_receiver
from .features import Features, make_features
from .models import DeepRx, StatefulNRX
from .simulation import (
    SNR_RE_OFFSET_DB,
    PilotConfig,
    SessionBatch,
    SessionGenerator,
    SimulationConfig,
)

BATCHES = 2500            # per stage
BATCH_SIZE = 16           # sessions
WINDOW = 8                # slots between two updates (truncated back-propagation through time)
MAX_GRAD_NORM = 0.5
SESSIONS_PER_SEED = 100_000

#: Weights of the terms that StatefulNRX adds to the bit loss.
CHANNEL_WEIGHT = 0.1      # negative log-likelihood of the posterior and of the prior
STATISTICS_WEIGHT = 0.1   # error of the statistics read from the slow state


@dataclass(frozen=True)
class Stage:
    model: str
    bits_per_symbol: int
    learning_rate: float              # peak of the one-cycle schedule
    init: Optional[str]               # stage whose weights this one starts from
    first_session: int                # the two stages of a modulation see different sessions
    #: Weight of the auxiliary channel loss, reduced linearly to 0 over the first half.
    aux_channel_weight: float = 0.0


STAGES: Dict[str, Stage] = {
    "deeprx-16qam": Stage("DeepRx", 4, 8e-4, None, 0, 0.3),
    "deeprx-16qam-2": Stage("DeepRx", 4, 3e-4, "deeprx-16qam", 40_000, 0.3),
    "deeprx-64qam": Stage("DeepRx", 6, 8e-4, "deeprx-16qam-2", 0, 0.3),
    "statefulnrx": Stage("StatefulNRX", 6, 3e-4, "deeprx-64qam", 40_000),
    "deeprx": Stage("DeepRx", 6, 3e-4, "deeprx-64qam", 40_000),
}


def training_config(bits_per_symbol: int, device: str = "cuda:0") -> SimulationConfig:
    """Training sessions: the test distribution with a wider mix of pilot patterns."""
    return SimulationConfig(
        bits_per_symbol=bits_per_symbol, device=device,
        snr_db={4: (-0.5, 23.5), 6: (18.5, 33.5)}[bits_per_symbol],
        pilots=PilotConfig(
            num_dmrs_symbols=(2, 1), num_dmrs_weights=(0.5, 0.5),
            comb_sizes=(2, 4, 8, 16, 24), comb_weights=(0.2, 0.15, 0.15, 0.25, 0.25),
            comb_offsets=("fixed", "varying"), comb_offset_weights=(0.5, 0.5)))


def session_batches(cfg: SimulationConfig, first: int, count: int,
                    batch_size: int) -> Iterator[SessionBatch]:
    """Batches of consecutive sessions, generated in a background thread."""
    batches: "queue.Queue" = queue.Queue(maxsize=4)

    def produce():
        try:
            generator = SessionGenerator(cfg, split="train")
            for i in range(first, first + count * batch_size, batch_size):
                batches.put(generator.batch(range(i, i + batch_size)))
        except Exception as error:                      # raised again in the training loop
            batches.put(error)

    threading.Thread(target=produce, daemon=True).start()
    for _ in range(count):
        item = batches.get()
        if isinstance(item, Exception):
            raise item
        yield item


def warm_start(model: DeepRx, source: DeepRx) -> None:
    """Copy ``source`` into ``model`` without changing the function that it computes.

    ``model`` may have more input channels, more LLRs per symbol or additional layers. New inputs
    and outputs get zero weights; the additional layers of StatefulNRX have no effect at their
    initialisation.
    """
    target = model.state_dict()
    for name, value in source.state_dict().items():
        target[name].zero_()
        target[name][tuple(slice(0, n) for n in value.shape)] = value
    model.load_state_dict(target)


def bit_loss(llr: torch.Tensor, features: Features) -> torch.Tensor:
    """Binary cross-entropy per transmitted bit."""
    loss = F.binary_cross_entropy_with_logits(llr.float(), features.bits, reduction="none")
    mask = features.data_mask.unsqueeze(2).expand_as(loss).float()
    return (loss * mask).sum() / mask.sum()


def channel_nll(mean: torch.Tensor, log_variance: torch.Tensor,
                channel: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the channel under a complex Gaussian, up to a constant.

    ``mean`` and ``channel``: ``[B, W, 2 R, ...]``, ``log_variance``: ``[B, W, ...]``.
    """
    re, im = ((mean.float() - channel) ** 2).chunk(2, dim=2)
    log_variance = log_variance.unsqueeze(2)
    return ((re + im) * torch.exp(-log_variance) + log_variance).mean()


class SessionStatistics:
    """Targets for the slow state: log10(speed), delay spread and SNR of each session,
    standardised with the mean and variance of the sessions seen so far."""

    def __init__(self):
        self.count, self.sum, self.squares = 0, torch.zeros(3), torch.zeros(3)

    def __call__(self, batch: SessionBatch) -> torch.Tensor:
        # The constant SNR offset has no effect after the standardisation. Without it, the numbers
        # are rounded as in the paper's training runs, which this code then repeats exactly.
        t = torch.tensor([[math.log10(s["speed_kmh"]), s["delay_spread_ns"],
                           s["snr_db"] - SNR_RE_OFFSET_DB] for s in batch.info])
        self.count += len(batch.info)
        self.sum += t.sum(0)
        self.squares += (t ** 2).sum(0)
        mean = self.sum / self.count
        std = (self.squares / self.count - mean ** 2).clamp_min(1e-12).sqrt()
        return ((t - mean) / std).to(batch.y.device)


def slice_slots(features: Features, first: int, last: int) -> Features:
    return Features(**{k: v[:, first:last] for k, v in vars(features).items()})


def train(name: str, seed: int, directory: Path, init: Optional[Path] = None,
          batches: int = BATCHES, batch_size: int = BATCH_SIZE, device: str = "cuda:0",
          log_every: int = 100) -> DeepRx:
    """Run one stage and return the trained receiver."""
    stage = STAGES[name]
    # The seed sets the initial weights and the training sessions.
    torch.manual_seed(seed)
    model = MODELS[stage.model](bits_per_symbol=stage.bits_per_symbol)
    if init is None and stage.init is not None:
        init = directory / f"{stage.init}.pt"
    if init is not None:
        warm_start(model, load_receiver(init))
    model = model.to(device).train()

    # The gradients of the parts that estimate the state are clipped separately, so that their
    # losses cannot slow down the training of the detector.
    estimators = ("floor_head.", "statistics_mlp.", "prediction_mlp.", "statistics_readout.")
    groups = [[p for n, p in model.named_parameters() if not n.startswith(estimators)],
              [p for n, p in model.named_parameters() if n.startswith(estimators)]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=stage.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=stage.learning_rate, total_steps=batches, pct_start=0.05)

    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / f"{name}.jsonl"
    log_path.write_text("")
    training = {"stage": name, "seed": seed, "batches": batches, "batch_size": batch_size}
    statistics = SessionStatistics()
    totals: Dict[str, float] = defaultdict(float)
    start = time.time()
    first_session = seed * SESSIONS_PER_SEED + stage.first_session
    data = session_batches(training_config(stage.bits_per_symbol, device), first_session, batches,
                           batch_size)

    for step, batch in enumerate(data, start=1):
        features = make_features(batch, stage.bits_per_symbol)
        if not torch.isfinite(features.x).all():        # a rare numerical failure of the simulator
            continue
        aux_weight = stage.aux_channel_weight * max(0.0, 1.0 - (step - 1) / (0.5 * batches))
        targets = statistics(batch) if isinstance(model, StatefulNRX) else None
        state = model.init_state(batch_size, device)

        for first in range(0, features.x.shape[1], WINDOW):
            window = slice_slots(features, first, first + WINDOW)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                llr, state, aux = model(window.x, state, return_aux=True)
            terms = {"bit_loss": bit_loss(llr, window)}
            loss = terms["bit_loss"]
            if aux_weight > 0:
                loss = loss + aux_weight * F.mse_loss(aux["channel"].float(),
                                                      window.channel_without_phase)
            if isinstance(model, StatefulNRX):
                terms["posterior_nll"] = channel_nll(
                    aux["posterior"], aux["posterior_log_variance"], window.channel[..., -1, :])
                terms["prior_nll"] = channel_nll(
                    aux["prior"], aux["prior_log_variance"], window.channel)
                loss = loss + CHANNEL_WEIGHT * (terms["posterior_nll"] + terms["prior_nll"])
                estimate = model.statistics_readout(aux["statistics"]).float()
                terms["statistics_mse"] = F.mse_loss(estimate,
                                                     targets[:, None].expand_as(estimate))
                loss = loss + STATISTICS_WEIGHT * terms["statistics_mse"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = sum(torch.nn.utils.clip_grad_norm_(g, MAX_GRAD_NORM) for g in groups if g)
            if torch.isfinite(loss) and torch.isfinite(norm):
                optimizer.step()
            else:
                totals["skipped"] += 1
                state = model.init_state(batch_size, device)
            if state is not None:
                state = state.detach()                  # the state goes on, the gradient stops

            with torch.no_grad():
                errors = ((llr > 0) != (window.bits > 0.5)) & window.data_mask.unsqueeze(2)
                totals["errors"] += float(errors.sum())
                totals["bits"] += float(window.data_mask.sum()) * stage.bits_per_symbol
                totals["windows"] += 1
                for k, v in terms.items():
                    totals[k] += float(v)
        schedule.step()

        if step % log_every == 0 or step == batches:
            n = max(totals["windows"], 1.0)
            record = {"step": step, "ber": totals["errors"] / max(totals["bits"], 1.0),
                      **{k: totals[k] / n for k in ("bit_loss", "posterior_nll", "prior_nll",
                                                    "statistics_mse") if k in totals},
                      "learning_rate": schedule.get_last_lr()[0],
                      "skipped_windows": int(totals["skipped"]),
                      "seconds": round(time.time() - start, 1)}
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"[{name} seed {seed}] " + "  ".join(
                f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                for k, v in record.items()), flush=True)
            totals.clear()
            save_receiver(directory / f"{name}.pt", model, dict(training, step=step))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Train one stage; see docs/training.md.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dir", type=Path, default=None, help="default: runs/seed<seed>")
    parser.add_argument("--init", type=Path, default=None,
                        help="checkpoint to start from (default: the previous stage in --dir)")
    parser.add_argument("--batches", type=int, default=BATCHES)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    train(args.stage, args.seed, args.dir or Path(f"runs/seed{args.seed}"), args.init,
          args.batches, args.batch_size, args.device, args.log_every)


if __name__ == "__main__":
    main()
