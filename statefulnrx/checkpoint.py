"""Saving and loading of trained receivers.

A checkpoint is a dict of plain values and tensors: ``model`` ("DeepRx" or "StatefulNRX"),
``config`` (constructor arguments), ``state_dict`` and ``training`` (how it was trained).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from .models import DeepRx, StatefulNRX

MODELS = {"DeepRx": DeepRx, "StatefulNRX": StatefulNRX}


def save_receiver(path: Union[str, Path], model: DeepRx,
                  training: Optional[Dict[str, Any]] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": type(model).__name__,
        "config": {"bits_per_symbol": model.bits_per_symbol, "num_rx": model.num_rx,
                   "width": model.width},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "training": training or {},
    }, path)


def load_receiver(path: Union[str, Path], device: str = "cpu") -> DeepRx:
    """The trained receiver in evaluation mode."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = MODELS[data["model"]](**data["config"])
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval()
