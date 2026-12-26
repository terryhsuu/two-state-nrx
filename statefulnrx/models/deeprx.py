"""DeepRx: a convolutional receiver that processes every slot on its own.

M. Honkala, D. Korpi and J. M. J. Huttunen, "DeepRx: Fully Convolutional Deep Learning Receiver,"
IEEE Trans. Wireless Commun., 2021.

The blocks, the dilations and the activation follow the paper. Two things differ, for this
version and for StatefulNRX alike:

* All blocks are 280 channels wide. The original width profile, scaled to the same number of
  parameters, did not train reliably on our data.
* Group normalisation replaces batch normalisation, which would remove the differences in level
  between sessions, and with them information about their SNR.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..features import num_input_channels

#: Dilation (OFDM symbols, subcarriers) of the convolutions of each residual block.
DILATIONS: Tuple[Tuple[int, int], ...] = (
    (1, 1), (1, 2), (1, 3), (2, 6), (3, 12), (2, 6), (1, 3), (1, 2), (1, 1))


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


def output_head(channels: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(group_norm(channels), nn.ReLU(inplace=True),
                         nn.Conv2d(channels, outputs, 1))


class SeparableConv(nn.Module):
    """A 3x3 convolution per channel, then a 1x1 convolution across channels."""

    def __init__(self, channels: int, dilation: Tuple[int, int]):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation,
                                   groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class ResidualBlock(nn.Module):
    """Pre-activation residual block, optionally conditioned by FiLM after its first norm."""

    def __init__(self, channels: int, dilation: Tuple[int, int]):
        super().__init__()
        self.norm1 = group_norm(channels)
        self.conv1 = SeparableConv(channels, dilation)
        self.norm2 = group_norm(channels)
        self.conv2 = SeparableConv(channels, dilation)
        self.act = nn.ReLU(inplace=True)
        # The block starts as the identity.
        nn.init.zeros_(self.conv2.pointwise.weight)
        nn.init.zeros_(self.conv2.pointwise.bias)

    def forward(self, x: torch.Tensor,
                film: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        """``film``: gain and bias, ``[B, channels]`` each. The gain is 1 + tanh(.), in (0, 2)."""
        v = self.norm1(x)
        if film is not None:
            gain, bias = film
            v = v * (1 + torch.tanh(gain)[:, :, None, None]) + bias[:, :, None, None]
        h = self.conv1(self.act(v))
        return x + self.conv2(self.act(self.norm2(h)))


class DeepRx(nn.Module):
    """Input features to LLRs. ``forward`` has the interface of StatefulNRX, with no state."""

    def __init__(self, bits_per_symbol: int = 6, num_rx: int = 4, width: int = 280,
                 extra_inputs: int = 0):
        super().__init__()
        self.bits_per_symbol, self.num_rx, self.width = bits_per_symbol, num_rx, width
        in_channels = num_input_channels(num_rx, bits_per_symbol) + extra_inputs
        self.stem = nn.Conv2d(in_channels, width, 3, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock(width, d) for d in DILATIONS])
        self.llr_head = output_head(width, bits_per_symbol)
        # Only for the auxiliary loss of the DeepRx training stages.
        self.channel_head = output_head(width, 2 * num_rx)

    def init_state(self, batch_size: int, device=None) -> None:
        return None

    def forward(self, x: torch.Tensor, state: None = None, return_aux: bool = False):
        """:param x: ``[B, W, C, S, K]``, W slots.
        :return: LLRs ``[B, W, q, S, K]`` (positive: the bit is 1) and the state (None); with
            ``return_aux`` also a dict with the output of the channel head.
        """
        llrs, channels = [], []
        for t in range(x.shape[1]):
            f = self.stem(x[:, t])
            for block in self.blocks:
                f = block(f)
            llrs.append(self.llr_head(f))
            if return_aux:
                channels.append(self.channel_head(f))
        llr = torch.stack(llrs, 1)
        return (llr, None, {"channel": torch.stack(channels, 1)}) if return_aux else (llr, None)
