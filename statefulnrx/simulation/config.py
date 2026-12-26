"""Simulation parameters: numerology, channel distribution, pilots and SNR.

Every SNR in this package is the SNR **per resource element** (RE) and receive antenna,
averaged over the session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

#: The simulator adds noise to the time-domain signal. The signal occupies 144 of the 256 FFT
#: bins and the noise all of them, so the SNR per RE is 10 log10(256 / 144) = 2.50 dB above the
#: SNR of the time-domain signal.
SNR_RE_OFFSET_DB = 2.5


@dataclass(frozen=True)
class LinkConfig:
    """5G NR uplink numerology: one transmit antenna, ``num_rx`` receive antennas."""

    num_prb: int = 12
    subcarrier_spacing: float = 30e3              # [Hz]
    num_symbols: int = 14                         # OFDM symbols per slot
    fft_size: int = 256
    carrier_frequency: float = 3.5e9              # [Hz]
    num_rx: int = 4
    #: Cyclic prefix in samples: the first symbol of a slot has the long one.
    cp_first: int = 22
    cp_other: int = 18
    #: OFDM symbols that contain DMRS, by the number of DMRS symbols per slot.
    dmrs_positions: Tuple[Tuple[int, ...], ...] = ((), (2,), (2, 11))
    #: Longest delay the discrete-time channel represents [s].
    max_delay: float = 3e-6

    @property
    def num_subcarriers(self) -> int:
        return 12 * self.num_prb

    @property
    def sampling_frequency(self) -> float:
        return self.fft_size * self.subcarrier_spacing

    @property
    def first_subcarrier(self) -> int:
        """FFT bin of the first occupied subcarrier; the allocation is centred."""
        return (self.fft_size - self.num_subcarriers) // 2

    @property
    def samples_per_slot(self) -> int:
        return (self.num_symbols * self.fft_size + self.cp_first
                + (self.num_symbols - 1) * self.cp_other)

    @property
    def slot_duration(self) -> float:
        return self.samples_per_slot / self.sampling_frequency

    def cp_lengths(self, num_slots: int) -> List[int]:
        """Cyclic-prefix length of every OFDM symbol in ``num_slots`` slots."""
        return ([self.cp_first] + [self.cp_other] * (self.num_symbols - 1)) * num_slots


@dataclass(frozen=True)
class ChannelConfig:
    """Tapped-delay-line (TDL) channel of 3GPP TR 38.901. All values are drawn per session."""

    tdl_models: Tuple[str, ...] = ("A", "B", "C", "D")
    tdl_weights: Optional[Tuple[float, ...]] = (0.3, 0.25, 0.3, 0.15)
    #: RMS delay spread, uniform [ns].
    delay_spread_ns: Tuple[float, float] = (30.0, 300.0)
    #: UE speed, log-uniform [km/h].
    speed_kmh: Tuple[float, float] = (1.0, 120.0)
    #: If given, the speed is drawn from this list instead.
    speed_grid_kmh: Optional[Tuple[float, ...]] = None
    #: Receive correlation: one-ring model of a uniform linear array, uniform draws [deg].
    angle_of_arrival_deg: Tuple[float, float] = (-60.0, 60.0)
    angular_spread_deg: Tuple[float, float] = (3.0, 15.0)
    antenna_spacing: float = 0.5                  # [wavelengths]
    #: Slow change of the path loss over the session, uniform, peak to peak [dB].
    path_loss_drift_db: Tuple[float, float] = (0.0, 2.0)
    #: Sinusoids per tap in the sum-of-sinusoids fading model. Sionna's default of 20 gives a
    #: line spectrum with lines ~0.3 f_D apart, which a 16 ms session can resolve at high speed.
    num_sinusoids: int = 256
    #: The channel is sampled every ``snapshot_stride`` samples and interpolated in between. 256
    #: samples (30 kHz) give about 77 snapshots per Doppler period at 120 km/h.
    snapshot_stride: int = 256


@dataclass(frozen=True)
class PilotConfig:
    """DMRS configuration, drawn per session. The other REs of a DMRS symbol carry data."""

    #: DMRS symbols per slot: 1 (OFDM symbol 2) or 2 (OFDM symbols 2 and 11).
    num_dmrs_symbols: Tuple[int, ...] = (2,)
    num_dmrs_weights: Optional[Tuple[float, ...]] = None
    #: A DMRS symbol has a pilot on every ``comb``-th subcarrier (NR DMRS type 1: 2).
    comb_sizes: Tuple[int, ...] = (2,)
    comb_weights: Optional[Tuple[float, ...]] = None
    #: "fixed": the same pilot subcarriers in every slot (NR). "varying": the comb is shifted from
    #: slot to slot, used only to diversify the training data.
    comb_offsets: Tuple[str, ...] = ("fixed",)
    comb_offset_weights: Optional[Tuple[float, ...]] = None


@dataclass(frozen=True)
class SimulationConfig:
    """One distribution of sessions. A session is ``num_slots`` consecutive slots of one user."""

    link: LinkConfig = field(default_factory=LinkConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    pilots: PilotConfig = field(default_factory=PilotConfig)
    bits_per_symbol: int = 6                      # 4: 16-QAM, 6: 64-QAM
    #: Session SNR per RE, uniform [dB].
    snr_db: Tuple[float, float] = (18.5, 33.5)
    num_slots: int = 32
    seed: int = 20260808
    device: str = "cuda:0"
